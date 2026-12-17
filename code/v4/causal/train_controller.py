"""Prospective supervised controller experiment; not the original clean-only claim.
Identical architecture and labelled data in all arms; intervention is routing.
Frozen original cortex, independent new train/validation/calibration/test partitions.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,json,time,zipfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from dataset import generate
from model import Cortex
from recalibrate import evaluate,xx
from causal_replay import selective

class Controller(nn.Module):
    def __init__(self,base,mode,matrix):
        super().__init__();self.base=base;self.mode=mode
        for p in base.parameters():p.requires_grad=False
        self.local_gate=nn.Sequential(nn.Linear(3,16),nn.Tanh(),nn.Linear(16,1))
        self.score_head=nn.Sequential(nn.Linear(9,32),nn.Tanh(),nn.Linear(32,1))
        self.register_buffer('matrix',torch.tensor(matrix,dtype=torch.float32))
    def forward(self,x):
        h,s=self.base.start(x);c=x.new_zeros(len(x),4);history=[];cost=[];precision_history=[]
        for k in range(6):
            low=[h]+s[:-1];r=[a-g(b) for a,g,b in zip(low,self.base.gen,s)]
            e=torch.stack([v.square().mean(1) for v in r],1).reshape(len(x),4,2).mean(2).clamp_min(1e-9).log()
            history.append(e)
            drive=torch.sigmoid(self.local_gate(torch.stack([e,c,torch.full_like(c,k/5)],dim=-1)).squeeze(-1))
            c=.5*c+.5*drive
            # Mean precision identical across spatial transformations of the same control signal.
            p=torch.exp(-c);cost.append((p.mean(1)-.9).square().mean())
            if self.mode=='off':routed=torch.ones_like(p)
            elif self.mode=='uniform':routed=p.mean(1,keepdim=True).expand_as(p)
            elif self.mode=='shift':routed=torch.roll(p,1,dims=1)
            elif self.mode=='atlas':routed=p@self.matrix
            elif self.mode=='atlas_rotated':
                B=torch.roll(torch.roll(self.matrix,1,dims=0),1,dims=1);routed=p@B
            else:routed=p
            precision_history.append(routed.mean())
            s,_,_,_=self.base.step(h,s,routed.repeat_interleave(2,dim=1))
        l=self.base.logits(s);hist=torch.stack(history,1)
        u=1-l.softmax(-1).amax(1,keepdim=True)
        z=self.score_head(torch.cat([hist.mean(1),hist[:,-1]-hist[:,0],u],1)).squeeze(1)
        return l,z,torch.stack(cost).mean(),torch.stack(precision_history).mean()

def load_data(a,z,seed):
    path=f'width{a.width}/seed{seed}/';old=json.loads(z.read(path+'data.json'))
    seen={tuple(r['atoms']) for rows in old.values() for r in rows}
    for folder,filename in [(a.v3_results,f'width{a.width}_seed{seed}_predictions.json'),(a.causal_results,f'width{a.width}_seed{seed}.json'),(a.atlas_results,f'width{a.width}_seed{seed}.json')]:
        d=json.loads((folder/filename).read_text())
        seen.update(tuple(r['atoms']) for k in ['reference','calibration','test'] for r in d[k])
    rng=np.random.default_rng(2026121900+seed)
    def mixed(n):
        rows=generate(n//2,rng,seen,'answerable')+generate(n//4,rng,seen,'ambiguous')+generate(n//4,rng,seen,'contradictory');rng.shuffle(rows);return rows
    return path,{'train':mixed(a.ntrain),'val':mixed(800),'calibration':generate(800,rng,seen,'answerable'),'test':mixed(1200)}

def main():
    p=argparse.ArgumentParser()
    for n in ['archive','v3-results','causal-results','atlas-results','matrix','out']:p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--width',type=int,default=128);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]);p.add_argument('--epochs',type=int,default=12);p.add_argument('--ntrain',type=int,default=4800);p.add_argument('--batch',type=int,default=256);a=p.parse_args();assert a.ntrain%4==0
    a.out.mkdir(parents=True,exist_ok=True);device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    M=pd.read_csv(a.matrix,index_col=0).to_numpy();res=[]
    with zipfile.ZipFile(a.archive) as z:
        import io
        for seed in a.seeds:
            start=time.time();path,D=load_data(a,z,seed);(a.out/f'splits_seed{seed}.json').write_text(json.dumps(D))
            W=torch.load(io.BytesIO(z.read(path+'models.pt')),map_location='cpu',weights_only=True)['cortex']
            def loader(k,shuffle=False,epoch=0):
                x=torch.from_numpy(xx(D[k]));y=torch.tensor([r['truth'] for r in D[k]],dtype=torch.long)
                return DataLoader(TensorDataset(x,y),batch_size=a.batch,shuffle=shuffle,generator=torch.Generator().manual_seed(seed*1000+epoch))
            def eval_split(net,k):
                net.eval();ls=[];ss=[];ps=[];losses=[]
                with torch.no_grad():
                    for x,y in loader(k):
                        x=x.to(device);y=y.to(device);l,s,c,pr=net(x);losses.append((nn.functional.binary_cross_entropy_with_logits(s,(y<0).float(),reduction='sum').item(),len(y)))
                        ls.append(l.cpu().numpy());ss.append(s.sigmoid().cpu().numpy());ps.append(float(pr))
                return np.concatenate(ls),np.concatenate(ss),sum(x for x,n in losses)/sum(n for x,n in losses),float(np.mean(ps))
            preds={}
            for mode in ['off','uniform','shift','local','atlas','atlas_rotated']:
                torch.manual_seed(seed);base=Cortex(48,width=a.width,layers=8);base.load_state_dict(W)
                net=Controller(base,mode,M).to(device);opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.002)
                best=float('inf');state=None;wait=0;hist=[]
                for ep in range(a.epochs):
                    net.train()
                    for x,y in loader('train',True,ep):
                        x=x.to(device);y=y.to(device);opt.zero_grad();l,s,c,_=net(x);good=y>=0
                        ce=nn.functional.cross_entropy(l[good],y[good]) if good.any() else 0
                        loss=nn.functional.binary_cross_entropy_with_logits(s,(y<0).float())+.25*ce+.1*c
                        loss.backward();nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],5);opt.step()
                    _,_,vl,_=eval_split(net,'val');hist.append(vl)
                    if vl<best:best=vl;state=copy.deepcopy(net.state_dict());wait=0
                    else:wait+=1
                    if wait>=4:break
                net.load_state_dict(state);torch.save({k:v for k,v in state.items() if not k.startswith('base.')},a.out/f'controller_{mode}_seed{seed}.pt')
                _,cs,_,_=eval_split(net,'calibration');l,s,_,pr=eval_split(net,'test');th=float(np.quantile(cs,.95,method='higher'))
                row=dict(seed=seed,width=a.width,mode=mode,**evaluate(D['test'],l,s,th),risk_at_85=selective(D['test'],l,s,.85),precision=pr,validation_bce=best,epochs=len(hist))
                res.append(row);preds[mode]={'score':s.tolist(),'pred':l.argmax(1).tolist(),'history':hist}
                if mode in ['local','atlas']:
                    for changed in ['off','uniform','shift','atlas_rotated']:
                        net.mode=changed
                        _,c2,_,_=eval_split(net,'calibration');l2,s2,_,pr2=eval_split(net,'test');th2=float(np.quantile(c2,.95,method='higher'))
                        name=mode+'_weights__'+changed
                        res.append(dict(seed=seed,width=a.width,mode=name,**evaluate(D['test'],l2,s2,th2),risk_at_85=selective(D['test'],l2,s2,.85),precision=pr2,validation_bce=best,epochs=len(hist)))
                        preds[name]={'score':s2.tolist(),'pred':l2.argmax(1).tolist()}
                    net.mode=mode
                (a.out/f'predictions_seed{seed}.json').write_text(json.dumps(preds));pd.DataFrame(res).to_csv(a.out/'metrics.csv',index=False);print(seed,mode,'val',best,'elapsed',round(time.time()-start),flush=True)
    pd.DataFrame(res).groupby('mode').mean(numeric_only=True).to_csv(a.out/'summary.csv')
if __name__=='__main__':main()
