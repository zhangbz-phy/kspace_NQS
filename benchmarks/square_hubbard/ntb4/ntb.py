import math
import torch
from torch import nn

class NTB(nn.Module):
    def __init__(self, orbitals=27, particles=6, determinants=64):
        super().__init__()
        self.orbitals=orbitals
        self.particles=particles
        self.determinants=determinants
        self.embed=nn.Embedding(2,200)
        pos=torch.arange(orbitals)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,200,2)/200)
        self.register_buffer("pos",torch.stack((pos.sin(),pos.cos()),-1).flatten(1))
        self.project=nn.Linear(200,32)
        self.layers=nn.Sequential(*(nn.TransformerEncoderLayer(32,16,32,dropout=0,batch_first=True) for _ in range(2)))
        self.weight=nn.Parameter(torch.randn(orbitals,32,determinants*particles*2)*.04)
        self.bias=nn.Parameter(torch.randn(orbitals,determinants*particles*2)*.02)

    def forward(self,occ):
        bits=torch.zeros(len(occ),self.orbitals,dtype=torch.long,device=occ.device).scatter_(1,occ,1)
        h=self.layers(self.project(self.embed(bits)+self.pos))
        # Project all orbitals using batched matrix multiplication; avoids expanding weights per sample.
        out=torch.bmm(h.transpose(0,1),self.weight).transpose(0,1)+self.bias
        selected=out[torch.arange(len(occ),device=occ.device)[:,None],occ]
        mat=torch.view_as_complex(selected.reshape(-1,self.particles,self.determinants,self.particles,2)).transpose(1,2)
        return torch.linalg.det(mat).sum(1)
