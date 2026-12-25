"""Normalized k-space wavefunctions, with ordered up/down momenta given as integers x+L*y."""
from pathlib import Path
import numpy as np
import torch
from ntb import NTB

def maps(L):
    x=np.arange(L*L)%L;y=np.arange(L*L)//L
    return [a%L+L*(b%L) for a,b in
            ((x,y),(-y,x),(-x,-y),(y,-x),(-x,y),(x,-y),(y,x),(-y,-x))]

def ordered(L,u,d):
    rows=np.asarray([u,d],dtype=int)
    if rows.shape!=(2,L*L//2) or np.any(rows<0) or np.any(rows>=L*L) or np.any(np.diff(rows)<=0):
        raise ValueError('Provide sorted, distinct momenta of each spin at half filling.')
    return rows, bool((rows%L).sum()%L==0 and (rows//L).sum()%L==0)

class Network4:
    def __init__(self,path='network4.pt',normalization='network4_norm.txt',device='cpu'):
        self.device=device
        self.net=NTB(32,16,256).to(device).eval()
        self.net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        self.norm=float(Path(normalization).read_text())

    @torch.no_grad()
    def __call__(self,up,dn):
        rows,allowed=ordered(4,up,dn)
        if not allowed:return 0j
        occ=[];signs=[]
        for p in maps(4):
            pair=p[rows]
            inv=sum(np.count_nonzero(pair[:,i,None]>pair[:,i+1:]) for i in range(7))
            u,d=np.sort(pair,axis=1)
            occ.extend([np.r_[u,16+d],np.r_[d,16+u]])
            signs.extend(2*[(-1.)**inv])
        amps=self.net(torch.as_tensor(np.array(occ),dtype=torch.long,device=self.device)).cpu().numpy()
        return complex((signs@amps).real/(16*self.norm))
