"""Four computational evidence streams; NOT a cellular or anatomical model."""
import math
import torch
from torch import nn
import torch.nn.functional as F

MODES=['off','uniform_static','uniform_adaptive','atlas_static','atlas_adaptive','atlas_perm1_adaptive','atlas_perm2_adaptive']
class GraphEncoder(nn.Module):
    def __init__(self,h):
        super().__init__();self.inp=nn.Linear(3,h)
        self.rel=nn.ModuleList([nn.Linear(h,h,bias=False) for _ in range(2)])
        self.update=nn.GRUCell(2*h,h)
    def forward(self,n,e):
        z=torch.tanh(self.inp(n))
        for _ in range(4):
            m=[torch.bmm(e[:,:,:,j],f(z))/e[:,:,:,j].sum(2,keepdim=True).clamp_min(1) for j,f in enumerate(self.rel)]
            z=self.update(torch.cat(m,dim=-1).flatten(0,1),z.flatten(0,1)).reshape_as(z)
        return torch.stack([(z*n[:,:,2:3]).sum(1),z.mean(1),z.amax(1),z.amin(1)],1)

class Meta(nn.Module):
    def __init__(self,task,dim,h,matrix,mode):
        super().__init__();self.mode=mode;self.task=task;self.h=h
        self.encoder=GraphEncoder(h) if task=='synthetic' else nn.Sequential(nn.Linear(dim,h),nn.LayerNorm(h),nn.GELU())
        self.slot=nn.Parameter(torch.zeros(1,4,h));nn.init.normal_(self.slot,std=.02)
        self.q=nn.Linear(h,h,bias=False);self.k=nn.Linear(h,h,bias=False);self.v=nn.Linear(h,h)
        self.gate=nn.Sequential(nn.Linear(3*h,h),nn.Sigmoid())
        self.norm=nn.LayerNorm(h)
        self.head=nn.Sequential(nn.Linear(4*h,2*h),nn.GELU(),nn.Linear(2*h,4 if task=='synthetic' else 3))
        self.register_buffer('atlas',torch.as_tensor(matrix,dtype=torch.float32))
    def prior(self):
        if self.mode=='off':return torch.eye(4,device=self.atlas.device)
        if self.mode.startswith('uniform'):return torch.ones_like(self.atlas)/4
        if 'perm1' in self.mode:
            idx=[2,0,3,1];return self.atlas[idx][:,idx]
        if 'perm2' in self.mode:
            idx=[3,2,1,0];return self.atlas[idx][:,idx]
        return self.atlas
    def forward(self,*inputs):
        z=self.encoder(*inputs)+self.slot
        prior=self.prior();history=[]
        for _ in range(3):
            if self.mode.endswith('adaptive'):
                q=self.q(z);k=self.k(z)
                w=(torch.bmm(q,k.transpose(1,2))/math.sqrt(self.h)+prior.clamp_min(1e-9).log()).softmax(-1)
            else:w=prior.expand(len(z),-1,-1)
            msg=torch.bmm(w,self.v(z))
            g=self.gate(torch.cat([z,msg,(z-msg).abs()],dim=-1))
            z=self.norm(z+g*msg);history.append(w)
        return self.head(z.flatten(1)),torch.stack(history,1).mean(1)
