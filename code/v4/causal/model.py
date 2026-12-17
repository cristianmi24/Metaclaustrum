"""Differentiable interlevel inference and zone-local monitoring.
The linear generative maps make the local gradient exact and avoid nested autograd.
"""
import torch
from torch import nn
import torch.nn.functional as F
class Cortex(nn.Module):
    def __init__(self,din,width=48,layers=4):
        super().__init__(); self.layers=layers; self.width=width
        self.encoder=nn.Linear(din,width)
        self.init=nn.ModuleList(nn.Linear(width,width) for _ in range(layers))
        self.gen=nn.ModuleList(nn.Linear(width,width) for _ in range(layers))
        self.prior=nn.Parameter(torch.zeros(width))
        self.readout=nn.Linear(width*layers,2)
    def start(self,x):
        h=torch.tanh(self.encoder(x))
        return h,[torch.tanh(f(h)) for f in self.init]
    def step(self,h,s,precision,eta=.22):
        low=[h]+s[:-1]
        r=[a-g(b) for a,g,b in zip(low,self.gen,s)]
        top=s[-1]-self.prior
        grads=[]
        for j,g in enumerate(self.gen):
            grad=-(r[j]*precision[:,j:j+1])@g.weight
            if j+1<self.layers: grad=grad+r[j+1]*precision[:,j+1:j+2]
            else: grad=grad+top
            grads.append(grad)
        new=[a-eta*b for a,b in zip(s,grads)]
        energy=torch.stack([v.square().mean(-1) for v in r],1)
        raw=torch.stack([v.square().mean(-1).sqrt() for v in grads],1).amax(1)
        obj=(energy*precision).mean()+top.square().mean()
        return new,energy,raw,obj
    def logits(self,s): return self.readout(torch.cat(s,dim=-1))
    def forward(self,x,steps=6):
        h,s=self.start(x); trace=[]; obj=[]
        for _ in range(steps):
            s,e,_,f=self.step(h,s,x.new_ones(len(x),self.layers)); trace.append(e); obj.append(f)
        return self.logits(s),torch.stack(trace,1),torch.stack(obj).mean()
class Hub(nn.Module):
    """One recurrent generative head per zone. Heads reconstruct their own error history."""
    def __init__(self,zones=4,hidden=16,latent=3):
        super().__init__(); self.zones=zones
        self.gru=nn.ModuleList(nn.GRU(1,hidden,batch_first=True) for _ in range(zones))
        self.mu=nn.ModuleList(nn.Linear(hidden,latent) for _ in range(zones))
        self.lv=nn.ModuleList(nn.Linear(hidden,latent) for _ in range(zones))
        self.dec=nn.ModuleList(nn.Linear(latent,1) for _ in range(zones))
    def forward(self,seq,sample=False):
        rec=[]; kl=[]
        for z in range(self.zones):
            h,_=self.gru[z](seq[:,:,z:z+1]); m=self.mu[z](h); v=self.lv[z](h).clamp(-6,4)
            latent=m+torch.randn_like(m)*torch.exp(v/2) if sample else m
            rec.append((self.dec[z](latent).squeeze(-1)-seq[:,:,z]).square())
            kl.append(.5*(m.square()+v.exp()-1-v).mean(-1))
        return torch.stack(rec,-1),torch.stack(kl,-1)
class Transformer(nn.Module):
    def __init__(self,din,width=48):
        super().__init__(); self.din=din; self.n=6; self.chunk=(din+5)//6
        self.proj=nn.Linear(self.chunk,width); self.pos=nn.Parameter(torch.zeros(1,6,width))
        self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout=0.0,batch_first=True),2)
        self.head=nn.Linear(width,2)
    def forward(self,x):
        x=F.pad(x,(0,6*self.chunk-self.din)).reshape(len(x),6,self.chunk)
        return self.head(self.enc(self.proj(x)+self.pos).mean(1))
def integrate(c,drive,dt=.1,tau=.25):
    import math
    a=math.exp(-dt/tau)
    return a*c+(1-a)*drive.clamp_min(0)
def group(e,zones):
    return torch.stack([v.mean(-1) for v in torch.tensor_split(e,zones,dim=-1)],-1)
def route(c,mode,layers,perm=None):
    if mode=='off': return c.new_zeros(len(c),layers)
    if mode in ('scalar','pooled'): return c.amax(1,keepdim=True).expand(-1,layers)
    if perm is not None: c=c[:,perm]
    idx=torch.repeat_interleave(torch.arange(c.shape[1],device=c.device), torch.tensor([v.numel() for v in torch.tensor_split(torch.arange(layers),c.shape[1])],device=c.device))
    return c[:,idx]
