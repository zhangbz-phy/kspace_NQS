"""Periodic half-filled pi-flux seeds for the square-lattice Hubbard model."""
import argparse
import json
from pathlib import Path
import numpy as np


def orbitals(side, shell):
    """Resolve the zero-energy shell only; all nonzero eigenstates are unchanged."""
    n=side**2
    x,y=np.divmod(np.arange(n),side)
    h=np.zeros((n,n)); mass=np.zeros_like(h); physical=np.zeros_like(h)
    bonds=[]
    for dx,dy,t in ((1,0,1.),(0,1,1.),(1,1,2**-.5),(1,-1,2**-.5)):
        src=np.arange(n);dst=(x+dx)%side*side+(y+dy)%side
        physical[src,dst]=physical[dst,src]=-t
        bonds.append((dst,t*t))
        if dx and dy:continue
        signs=np.ones(n) if dx else (-1.)**x
        h[src,dst]=h[dst,src]=-signs
        perturb=(-1.)**x if dx else (-1.)**y*(shell=="xy")
        mass[src,dst]=mass[dst,src]=-signs*perturb
    for i in range(n):
        right=bonds[0][0][i];top=bonds[1][0][i];corner=bonds[1][0][right]
        assert h[i,right]*h[right,corner]*h[corner,top]*h[top,i]==-1
    eig,u=np.linalg.eigh(h);z=u[:,abs(eig)<1e-9];occupied=u[:,eig < -1e-9]
    if z.shape[1]:
        ez,uz=np.linalg.eigh(z.T@mass@z)
        assert np.min(abs(ez))>1e-8
        occupied=np.c_[occupied,z@uz[:,ez<0]]
    sign=(-1.)**(x+y)
    projector=occupied@occupied.T
    np.testing.assert_allclose(projector+sign[:,None]*projector*sign,np.eye(n),atol=2e-13)
    bare=2*np.sum(physical*projector)/n+6.
    return occupied,bonds,bare,z.shape[1]


def measure(L,shell,seed,chains,warm,frames,stride):
    R,bonds,bare,zeros=orbitals(L,shell)
    rng=np.random.default_rng(seed);n=L*L;m=n//2
    ids=np.arange(chains); sites=np.arange(n); x,y=np.divmod(sites,L)
    u=np.tile(sites[(x+y)%2==0],(chains,1))
    d=np.tile(sites[(x+y)%2==1],(chains,1))
    for i in range(chains//2):u[i],d[i]=d[i].copy(),u[i].copy()
    # Chiral partners imply |det R_down|=|det R_up| on singly occupied states.
    # The Metropolis ratio equals the fourth power of the up-spin row ratio.
    X=R@np.linalg.inv(R[u]);moves=0;accept=0;samples=[]
    for step in range(warm+frames*stride):
        i=rng.integers(m,size=chains);j=rng.integers(m,size=chains)
        src=u[ids,i];dst=d[ids,j]
        ratio=X[ids,dst,i]
        ok=rng.random(chains)<np.minimum(1.,abs(ratio))**4
        a=ids[ok];ii=i[ok];jj=j[ok];to=dst[ok]
        if len(a):
            col=X[a,:,ii].copy();row=X[a,to,:].copy();row[np.arange(len(a)),ii]-=1
            X[a]-=col[:,:,None]*row[:,None,:]/ratio[ok,None,None]
            u[a,ii]=to;d[a,jj]=src[ok]
        if (step+1)%64==0:
            exact=R@np.linalg.inv(R[u])
            np.testing.assert_allclose(X,exact,rtol=1e-6,atol=1e-7)
            X=exact
        if step<warm:continue
        moves+=chains;accept+=len(a)
        if (step+1-warm)%stride:continue
        spins=-np.ones((chains,n));spins[ids[:,None],u]=1
        m2=sum(t2*(1-3*spins*spins[:,neigh]).sum(1) for neigh,t2 in bonds)
        samples.append(m2)
    obs=np.stack(samples);per_chain=obs.mean(0)
    def energy(v):return -2*v/(n*(24+np.sqrt(24**2+4*v)))
    mean=per_chain.mean();jack=energy((chains*mean-per_chain)/(chains-1))
    return dict(L=L,zero_modes=zeros,shell=shell if zeros else "closed",seed=seed,chains=chains,
        warmup_proposals=warm,frames=frames,proposals_per_frame=stride,acceptance=accept/moves,
        m2=float(mean),m2_chain=per_chain.tolist(),bare_energy=float(bare),projected_energy=0.,
        alpha=float(2/(24+np.sqrt(24**2+4*mean))),energy_per_site=float(energy(mean)),
        chain_se=float(np.sqrt(chains-1)*jack.std()),half_energies=[float(energy(a.mean())) for a in np.array_split(obs,2)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("L",type=int,choices=(6,8,10));p.add_argument("out",type=Path)
    p.add_argument("--shell",choices=("x","xy"),default="x")
    p.add_argument("--seed",type=int,default=772310);p.add_argument("--chains",type=int,default=48)
    p.add_argument("--warm",type=int,default=3000);p.add_argument("--frames",type=int,default=240)
    p.add_argument("--stride",type=int,default=24)
    args=p.parse_args()
    out=measure(args.L,args.shell,args.seed,args.chains,args.warm,args.frames,args.stride)
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!="m2_chain"},flush=True)
