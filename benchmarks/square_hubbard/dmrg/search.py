"""Fixed Hubbard Hamiltonian, spin-singlet MPS, and a sweep over bond dimension."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

def ordering(L):
    if L==2:return [(0,0),(1,0),(1,1),(0,1)]
    sites=[]
    for y in range(0,L,2):
        for x in (range(0,L,2) if y%4==0 else range(L-2,-1,-2)):
            sites.extend([(x,y),(x+1,y),(x+1,y+1),(x,y+1)])
    assert len(set(sites))==L*L
    return sites

def integrals(driver,sites,L,cluster):
    n=len(sites); h=np.zeros((n,n));u=np.zeros((n,n,n,n))
    for i,(x,y) in enumerate(sites):
        u[i,i,i,i]=24.
        for j,(xx,yy) in enumerate(sites):
            if i==j or (cluster and (x//2,y//2)!=(xx//2,yy//2)):continue
            if cluster=='dimers' and (x//2,y)!=(xx//2,yy):continue
            dx=min(abs(x-xx),L-abs(x-xx));dy=min(abs(y-yy),L-abs(y-yy))
            if dx+dy==1:h[i,j]=-1.
            elif dx==dy==1:h[i,j]=-2**-.5
    if not cluster and L>2:assert np.all((h!=0).sum(1)==8)
    return driver.get_qc_mpo(h1e=h,g2e=u,ecore=0.,iprint=0)

def spin_op(driver,sites,q,fac):
    x,y=np.array(sites).T;arg=q[0]*x+q[1]*y
    weights=np.cos(arg[:,None]-arg[None,:])
    n=len(sites);expr=driver.expr_builder()
    for i in range(n):
        for j in range(n):
            if abs(weights[i,j])<1e-12:continue
            expr.add_term("((C+D)2+(C+D)2)0",[i,i,j,j],float(fac*weights[i,j]/n**2))
    return driver.get_mpo(expr.finalize(),iprint=0)

def exact_small(sites):
    from itertools import combinations
    from scipy.linalg import eigh
    n=len(sites);p=list(combinations(range(n),n//2))
    conf=[sum(1<<i for i in a)+sum(1<<(i+n) for i in b) for a in p for b in p]
    look={a:i for i,a in enumerate(conf)}
    H=np.zeros((len(conf),len(conf)))
    for col,a in enumerate(conf):
        H[col,col]=24*(a&(a>>n)&((1<<n)-1)).bit_count()
        for i,(x,y) in enumerate(sites):
            for j,(xx,yy) in enumerate(sites):
                if i==j:continue
                amp=-1. if abs(x-xx)+abs(y-yy)==1 else -2**-.5
                for sp in (0,n):
                    fr,to=j+sp,i+sp
                    if (a>>fr)&1 and not (a>>to)&1:
                        mid=(1<<max(fr,to))-(1<<(min(fr,to)+1))
                        H[look[a^(1<<fr)^(1<<to)],col]+=amp*(-1)**((a&mid).bit_count())
    ev,vec=eigh(H,subset_by_index=[0,0])
    def obs(q):
        sign=np.exp(1j*(np.array(sites)@q))
        field=[sum(sign[i]*(((a>>i)&1)-((a>>(n+i))&1)) for i in range(n)) for a in conf]
        return 3*np.sum(abs(np.array(field)*vec[:,0])**2)/(4*n*n)
    return ev[0],obs(np.array([np.pi,np.pi])),obs(np.array([np.pi,0]))

def main(a):
    L=a.L;n=L*L;folder=Path(a.out);folder.mkdir(exist_ok=True,parents=True)
    work=folder/'mps';work.mkdir(exist_ok=True)
    driver=DMRGDriver(scratch=str(work),symm_type=SymmetryTypes.SU2,stack_mem=5<<30,n_threads=a.threads)
    driver.initialize_system(n_sites=n,n_elec=n,spin=0,orb_sym=[0]*n)
    sites=ordering(L) if a.layout=='blocks' else [(x,y) for y in range(L) for x in
          (range(L) if y%2==0 else range(L-1,-1,-1))]
    full=integrals(driver,sites,L,False)
    stagefile=folder/'stages.json'
    fac=-np.sqrt(3)/2
    order_ops=[spin_op(driver,sites,q,fac) for q in [(np.pi,np.pi),(np.pi,0),(0,np.pi),(0,0)]]
    def measure(tag,M,ket,sw):
        ident=driver.get_identity_mpo()
        norm=driver.expectation(ket,ident,ket)
        e=driver.expectation(ket,full,ket)/norm
        mags=[driver.expectation(ket,op,ket)/norm for op in order_ops]
        r=dict(tag=tag,M=M,energy=e/n,m2=mags[0],stripe_x=mags[1],stripe_y=mags[2],
               S2=mags[3]*n*n,norm=norm,sweep_energy=sw/n)
        print('measured',r,flush=True);return r
    if a.resume:
        rows=json.loads(stagefile.read_text());ket=driver.load_mps(tag='KET')
    else:
        rows=[];ket=driver.get_mps_from_csf_coefficients(['+-'*(n//2)],np.array([1.]),tag='KET',iprint=0)
        cl=full if L==2 else integrals(driver,sites,L,a.seed)
        e=driver.dmrg(cl,ket,n_sweeps=12,bond_dims=[24]*2+[32]*10,
                      noises=[1e-5,1e-6]+[0.]*10,thrds=[1e-11],tol=1e-10,iprint=1)
        row=measure(a.seed,32,ket,e);rows.append(row)
        ref_initial=(24-np.sqrt(24**2+16))/4 if a.seed=='dimers' else exact_small(ordering(2))[0]/4
        assert abs(e/n-ref_initial)<1e-7, 'isolated initial clusters have not converged'
        if L==2:
            ref=exact_small(sites);print('exact check',ref,flush=True)
            assert abs(row['energy']*n-ref[0])<1e-8
            assert abs(row['m2']-ref[1])<1e-7 and abs(row['stripe_x']-ref[2])<1e-7
            assert abs(row['S2'])<1e-7
        stagefile.write_text(json.dumps(rows,indent=2))
    for M in a.dims:
        if any(r['tag']=='full' and r['M']==M for r in rows):continue
        last=rows[-1]['M']
        e=driver.dmrg(full,ket,n_sweeps=a.sweeps,bond_dims=[M]*a.sweeps,
                      noises=[1e-5,1e-7]+[0.]*(a.sweeps-2),
                      thrds=[1e-8,1e-9,1e-10],tol=1e-9,iprint=1)
        rows.append(measure('full',M,ket,e))
        assert abs(rows[-1]['S2'])<1e-6 and abs(rows[-1]['norm']-1)<1e-8
        ket.deep_copy(f'D{M}')
        stagefile.write_text(json.dumps(rows,indent=2))
    (folder/'geometry.json').write_text(json.dumps(sites))
    driver.finalize()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('L',type=int);p.add_argument('out')
    p.add_argument('--dims',type=int,nargs='*',default=[]);p.add_argument('--sweeps',type=int,default=6)
    p.add_argument('--threads',type=int,default=8);p.add_argument('--resume',action='store_true')
    p.add_argument('--layout',choices=['blocks','snake'],default='blocks')
    p.add_argument('--seed',choices=['plaquette','dimers'],default='plaquette')
    main(p.parse_args())
