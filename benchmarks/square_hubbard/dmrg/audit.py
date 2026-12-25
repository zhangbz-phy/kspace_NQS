"""Reload a frozen singlet MPS; verify the torus spin sum rule and measure bond modulation."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from pyblock2.driver.core import DMRGDriver,SymmetryTypes
from search import integrals,ordering,spin_op

def main(args):
    src=Path(args.folder)
    L=args.L;n=L*L;tag=f'D{args.M}'
    out=src/f'audit{args.M}';work=out/'mps';work.mkdir(exist_ok=True,parents=True)
    for p in (src/'mps').glob(f'*.{tag}.*'):
        shutil.copy2(p,work/p.name)
    dr=DMRGDriver(scratch=str(work),symm_type=SymmetryTypes.SU2,n_threads=args.threads,stack_mem=5<<30)
    dr.initialize_system(n_sites=n,n_elec=n,spin=0,orb_sym=[0]*n)
    info=dr.bw.brs.MPSInfo(0)
    info.load_data(str(src/'mps'/'KET-mps_info.bin'));info.tag=tag
    info.save_data(str(work/f'{tag}-mps_info.bin'))
    ket=dr.load_mps(tag)
    norm=dr.expectation(ket,dr.get_identity_mpo(),ket)
    assert abs(norm-1)<1e-8
    def ex(op): return float(dr.expectation(ket,op,ket)/norm)
    sites=ordering(L) if args.layout=='blocks' else [(x,y) for y in range(L) for x in
            (range(L) if y%2==0 else range(L-1,-1,-1))]
    H=integrals(dr,sites,L,False)
    energy=ex(H)/n
    ref=next(x for x in json.loads((src/'stages.json').read_text()) if x['tag']=='full' and x['M']==args.M)
    assert abs(energy-ref['energy'])<1e-8
    U=np.zeros((n,n,n,n));i=np.arange(n);U[i,i,i,i]=1.
    double=ex(dr.get_qc_mpo(h1e=np.zeros((n,n)),g2e=U,ecore=0.,iprint=0))/n
    fac=-np.sqrt(3)/2
    sq=np.zeros((L,L))
    for ix in range(L):
        for iy in range(L):
            if (ix,iy)>((-ix)%L,(-iy)%L):
                sq[ix,iy]=sq[-ix,-iy];continue
            sq[ix,iy]=ex(spin_op(dr,sites,2*np.pi*np.array([ix,iy])/L,fac))
    sum_rule=.75*(1-2*double)
    assert abs(sq.sum()-sum_rule)<2e-7
    assert abs(sq[L//2,L//2]-ref['m2'])<1e-8 and sq.min()>-1e-8
    def bonds(dx,dy,parity):
        pairs=[]
        for i,(x,y) in enumerate(sites):
            if (x if dx else y)%2!=parity:continue
            pairs.append((i,sites.index(((x+dx)%L,(y+dy)%L))))
        b=dr.expr_builder()
        for i,j in pairs:
            b.add_term("((C+D)2+(C+D)2)0",[i,i,j,j],fac/len(pairs))
        return ex(dr.get_mpo(b.finalize(),iprint=0))
    bond={f'{axis}_{p}':bonds(dx,dy,p) for axis,dx,dy in [('x',1,0),('y',0,1)] for p in [0,1]}
    result=dict(M=args.M,L=L,energy_per_site=energy,norm=norm,full_structure_factor_over_N=sq.tolist(),
                neel=sq[L//2,L//2],stripe_x=sq[L//2,0],stripe_y=sq[0,L//2],
                strongest_index=list(map(int,np.unravel_index(sq.argmax(),sq.shape))),double=double,
                sum_rule_error=sq.sum()-sum_rule,even_odd_bonds=bond,
                Dx=(bond['x_0']-bond['x_1'])/2,Dy=(bond['y_0']-bond['y_1'])/2)
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    (out/'geometry.json').write_text(json.dumps(sites))
    print(json.dumps(result),flush=True);dr.finalize()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('L',type=int);p.add_argument('folder');p.add_argument('M',type=int)
    p.add_argument('--threads',type=int,default=8);p.add_argument('--layout',default='blocks')
    main(p.parse_args())
