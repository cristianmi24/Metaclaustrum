"""Run a clean-only training protocol and held-out clean calibration.
All inference paths retain the same cortical weights, except the Transformer.
Logical iterations are not wall-clock savings; full-batch masked evaluation is used.
"""
import argparse,json,time,copy,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from dataset import splits,DIM
from model import Cortex,Hub,Transformer,group,route,integrate
from metrics import evaluate
def tensors(rows,dev):
    return torch.tensor([r['x'] for r in rows],device=dev),torch.tensor([r['truth'] for r in rows],device=dev)
def train_object(model,train,val,epochs,batch,dev,cortex):
    x,y=tensors(train,dev); vx,vy=tensors(val,dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.002); best=None; bestloss=float('inf'); history=[]
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(x),device=dev).split(batch):
            opt.zero_grad()
            if cortex: logits,_,energy=model(x[ix]); loss=F.cross_entropy(logits,y[ix])+.025*energy
            else: loss=F.cross_entropy(model(x[ix]),y[ix])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        model.eval()
        with torch.no_grad():
            l=model(vx)[0] if cortex else model(vx)
            ce=float(F.cross_entropy(l,vy)); acc=float((l.argmax(1)==vy).float().mean())
        history.append(dict(epoch=epoch+1,val_loss=ce,val_accuracy=acc))
        if (epoch+1)%10==0 or epoch==0: print('cortex' if cortex else 'transformer',epoch+1, 'val_acc',round(acc,4),flush=True)
        if ce<bestloss: bestloss=ce; best=copy.deepcopy(model.state_dict())
    model.load_state_dict(best); return history
@torch.no_grad()
def traces(model,x):
    return torch.cat([model(b)[1] for b in x.split(128)])
def fit_hub(cortex,train,dev,z,epochs):
    x,_=tensors(train,dev); raw=group(traces(cortex,x),z)
    log=raw.clamp_min(1e-9).log(); mean=log.mean((0,1)); std=log.std((0,1)).clamp_min(.05); seq=(log-mean)/std
    hub=Hub(z).to(dev); opt=torch.optim.AdamW(hub.parameters(),lr=.003)
    for _ in range(epochs):
        for ix in torch.randperm(len(seq),device=dev).split(128):
            rec,kl=hub(seq[ix],sample=True); loss=rec.mean()+.01*kl.mean()
            opt.zero_grad(); loss.backward(); opt.step()
    hub.eval()
    return hub,mean,std
@torch.no_grad()
def monitor_scores(hub,seq):
    rec,kl=hub(seq); return rec+.01*kl
@torch.no_grad()
def simulate(cortex,x,hub,mu,sd,theta,mode,perm=None,critical=None,steps=6):
    h,s=cortex.start(x); z=len(mu); c=x.new_zeros(len(x),z); peak=x.new_zeros(len(x))
    active=torch.ones(len(x),dtype=torch.bool,device=x.device); elapsed=x.new_zeros(len(x))
    halted=torch.zeros_like(active); seq=[]; rawgrad=[]
    for k in range(steps):
        control=route(c,mode,cortex.layers,perm)
        p=torch.exp(-.35*control.clamp(0,8))
        new,e,g,_=cortex.step(h,s,p)
        s=[torch.where(active[:,None],b,a) for a,b in zip(s,new)]
        seq.append((group(e,z).clamp_min(1e-9).log()-mu)/sd)
        score=monitor_scores(hub,torch.stack(seq,1))[:,-1]
        c_new=integrate(c,(score-theta).clamp_min(0)); c=torch.where(active[:,None],c_new,c)
        peak=torch.maximum(peak,c.amax(1)); elapsed+=active.float()
        rawgrad.append(g)
        if critical is not None:
            brake=(c.amax(1)>critical)&active if mode!='off' else torch.zeros_like(active)
            halted|=brake
            # At least three samples, raw RMS gradient rather than self-normalised ratio.
            converged=(g<.001)&active if k>=2 else torch.zeros_like(active)
            active&=~(brake|converged)
    return cortex.logits(s),peak,halted,elapsed
def npy(a): return a.detach().cpu().numpy()
def run(seed,a):
    torch.manual_seed(seed); np.random.seed(seed); dev=a.device
    data=splits(seed,a.train,a.val,a.test)
    root=Path(a.out)/f'seed{seed}';root.mkdir(parents=True,exist_ok=True)
    (root/'data.json').write_text(json.dumps(data))
    cortex=Cortex(DIM,width=a.width,layers=a.layers).to(dev)
    target=sum(p.numel() for p in cortex.parameters())
    # Parameter match by nearest analytic count; instantiate only selected width.
    def tf_count(w):
        # two encoder layers; each has attention, two feedforward layers and layer norms
        return 2*(8*w*w+11*w)+(int((DIM+5)//6)+1+6+2)*w+2
    tf_width=min(range(8, max(16,a.width*3)+1,4),key=lambda w:abs(tf_count(w)-target))
    tf=Transformer(DIM,width=tf_width).to(dev)
    histories={'cortex':train_object(cortex,data['train'],data['validation'],a.epochs,a.batch,dev,True),
               'transformer':train_object(tf,data['train'],data['validation'],a.epochs,a.batch,dev,False)}
    cx,_=tensors(data['calibration'],dev); tx,_=tensors(data['test'],dev)
    res={}; preds={}
    def save_eval(name,logits,score,abstain,steps,ranking_logits=None,**meta):
        res[name]=evaluate(data['test'],npy(logits),npy(score),npy(abstain),npy(steps),None if ranking_logits is None else npy(ranking_logits))|meta
        # Score the displayed order explicitly; truth class is converted to choice index.
        p=npy(logits).argmax(1)
        preds[name]=[dict(score=float(s),abstain=bool(b),truth_prediction=int(t),choice_index=r['choices'].index(int(t)),steps=float(k)) for s,b,t,r,k in zip(npy(score),npy(abstain),p,data['test'],npy(steps))]
    with torch.no_grad():
        for name,model,is_cortex in [('cortex_confidence',cortex,True),('transformer_confidence',tf,False)]:
            c=model(cx)[0] if is_cortex else model(cx); l=model(tx)[0] if is_cortex else model(tx)
            score=1-l.softmax(-1).amax(1); threshold=torch.quantile(1-c.softmax(-1).amax(1),.95)
            save_eval(name,l,score,score>threshold,tx.new_full((len(tx),),6 if is_cortex else 1),threshold=float(threshold),parameters=sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        cal_trace=traces(cortex,cx).clamp_min(1e-9).log()
        test_trace=traces(cortex,tx).clamp_min(1e-9).log()
        m=cal_trace.mean((0,1)); sd=cal_trace.std((0,1)).clamp_min(.05)
        cs=((cal_trace-m)/sd).abs().amax((1,2))
        ts=((test_trace-m)/sd).abs().amax((1,2))
        threshold=torch.quantile(cs,.95)
        save_eval('temporal_energy',cortex(tx)[0],ts,ts>threshold,tx.new_full((len(tx),),6),threshold=float(threshold),parameters=target)
    for z in a.zones:
        print('hub zones',z,flush=True)
        hub,mu,sd=fit_hub(cortex,data['train'],dev,z,a.hub_epochs)
        with torch.no_grad():
            cal_seq=(group(traces(cortex,cx),z).clamp_min(1e-9).log()-mu)/sd
            theta=torch.quantile(monitor_scores(hub,cal_seq).reshape(-1,z),.8,dim=0)
            modes=['scalar'] if z==1 else ['pooled','local','shuffled','off']
            for mode in modes:
                perm=list(range(z-1,-1,-1)) if mode=='shuffled' else None
                _,p,_,_=simulate(cortex,cx,hub,mu,sd,theta,mode,perm)
                crit=torch.quantile(p,.95).clamp_min(.0001)
                scores,peak,abstain,steps=simulate(cortex,tx,hub,mu,sd,theta,mode,perm,crit)
                # Ranking score is obtained from a fixed-horizon diagnostic pass, not a truncated trace.
                full_l,full_peak,_,_=simulate(cortex,tx,hub,mu,sd,theta,mode,perm)
                name=f'{mode}_{z}'
                save_eval(name,scores,full_peak,abstain,steps,ranking_logits=full_l,threshold=float(crit),parameters=sum(p.numel() for p in cortex.parameters())+sum(p.numel() for p in hub.parameters()),theta=npy(theta).tolist())
                if mode=='local' and z==4:
                    # Noise stress test on the same examples, with thresholds frozen.
                    for sigma in (.1,.2,.4,.8):
                        noisy=tx+torch.randn_like(tx)*sigma
                        l,_,b,k=simulate(cortex,noisy,hub,mu,sd,theta,mode,perm,crit)
                        fl,f,_,_=simulate(cortex,noisy,hub,mu,sd,theta,mode,perm)
                        save_eval(f'local_4_noise_{sigma}',l,f,b,k,ranking_logits=fl,threshold=float(crit))
        torch.save(dict(model=hub.state_dict(),mean=mu.cpu(),std=sd.cpu(),theta=theta.cpu()),root/f'hub_{z}.pt')
    torch.save(dict(cortex=cortex.state_dict(),transformer=tf.state_dict()),root/'models.pt')
    out=dict(seed=seed,history=histories,metrics=res,predictions=preds,
        width=a.width,transformer_width=tf_width,majority_test_accuracy=max(sum(r['truth']==k for r in data['test']) for k in (0,1))/sum(r['truth']>=0 for r in data['test']))
    tmp=root/'results.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(root/'results.json')
    print(seed,{k:{m:round(v[m],3) for m in ('answerable_accuracy','auroc','coverage','selective_risk') if v[m] is not None} for k,v in res.items() if 'noise' not in k},flush=True)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=1600);p.add_argument('--val',type=int,default=300);p.add_argument('--test',type=int,default=600)
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--hub-epochs',type=int,default=15);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--zones',nargs='+',type=int,choices=[1,2,4,8],default=[1,2,4,8])
    p.add_argument('--layers',type=int,default=8);p.add_argument('--out',default='results');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    assert a.layers>=max(a.zones) and a.test>=4; torch.set_num_threads(a.threads); start=time.time(); records=[run(s,a) for s in a.seeds]
    agg={}
    for k in records[0]['metrics']:
        agg[k]={}
        for m,v in records[0]['metrics'][k].items():
            if isinstance(v,(int,float)) and all(isinstance(r['metrics'][k].get(m),(int,float)) for r in records):
                vs=[r['metrics'][k][m] for r in records];agg[k][m]=dict(mean=float(np.mean(vs)),sd=float(np.std(vs,ddof=1)) if len(vs)>1 else None)
    (Path(a.out)/'summary.json').write_text(json.dumps(dict(config=vars(a),torch=torch.__version__,python=platform.python_version(),elapsed_s=time.time()-start,aggregate=agg),indent=2))
if __name__=='__main__': main()
