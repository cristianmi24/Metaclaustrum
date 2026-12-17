"""Fixed pre-specified counterfactual intervention of routing; frozen cortex.
Local precision history is replayed to each control, conserving intervention dose
per example and step for uniform and permuted controls. No optimizer/test tuning.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from recalibrate import load_weights,batch_trace,trace,ranks,uncertainty,score,xx,linear,evaluate
from dataset import generate
def replay(w,x,precision):
    h=np.tanh(linear(x,w,'encoder'))
    s=[np.tanh(linear(h,w,f'init.{j}')) for j in range(8)]; es=[]
    for k in range(6):
        p=precision[:,k]; low=[h]+s[:-1]
        r=[a-linear(b,w,f'gen.{j}') for j,(a,b) in enumerate(zip(low,s))]
        grads=[]
        for j in range(8):
            g=-(r[j]*p[:,j:j+1])@w[f'gen.{j}.weight']
            g+=r[j+1]*p[:,j+1:j+2] if j<7 else s[-1]-w['prior']
            grads.append(g)
        s=[a-.22*g for a,g in zip(s,grads)]
        es.append(np.log(np.maximum(np.stack([np.mean(v*v,axis=1) for v in r],1).reshape(len(x),4,2).mean(2),1e-9)))
    return linear(np.concatenate(s,1),w,'readout'),np.stack(es,1)
def batched(w,x,p):
    o=[replay(w,x[i:i+128],p[i:i+128]) for i in range(0,len(x),128)]
    return tuple(np.concatenate([v[j] for v in o]) for j in (0,1))
def policy(w,rows,ref,seed,matrix):
    x=xx(rows); L,E,P=batch_trace(w,x,'local',ref)
    out={}
    for mode in ['local','off','uniform','atlas','atlas_rot1','atlas_rot2','atlas_rot3']:
        if mode=='local': p=P
        elif mode=='off': p=np.ones_like(P)
        elif mode=='uniform': p=np.repeat(P.mean(2,keepdims=True),8,2)
        elif mode.startswith('atlas'):
            B=matrix if mode=='atlas' else np.roll(np.roll(matrix,int(mode[-1]),axis=0),int(mode[-1]),axis=1)
            p=np.repeat(P[:,:,::2]@B,2,axis=2).astype(np.float32)
        else:
            rng=np.random.default_rng(seed);idx=rng.permutation(len(P))
            # Randomly exchange histories across examples then match mean precision
            # by reusing each example's own sorted vector with the donor's rank order.
            order=np.argsort(P[idx],axis=2,kind='stable')
            p=np.empty_like(P);np.put_along_axis(p,order,np.sort(P,axis=2),axis=2)
        if mode not in ['off']:assert np.allclose(p.mean(2),P.mean(2),atol=1e-6)
        l,e=batched(w,x,p)
        if mode=='local':assert np.allclose(l,L,atol=1e-6)
        u,a=score(l,e,ref)
        out[mode]=(l,(u+a)/2,p.mean())
        if mode=='off':out['confidence']=(l,u,p.mean())
    return out
def selective(rows,l,s,coverage):
    y=np.array([r['truth'] for r in rows]);error=(y<0)|(l.argmax(1)!=y)
    # Deterministic tie order (test is shuffled without labels for ties).
    idx=np.argsort(s,kind='stable')[:int(coverage*len(y))]
    return float(error[idx].mean())
def run(a):
    a.out.mkdir(exist_ok=True,parents=True); metrics=[]
    with zipfile.ZipFile(a.archive) as z:
        for width in a.widths:
            for seed in range(5):
                start=time.time();path=f'width{width}/seed{seed}/'
                w=load_weights(z.read(path+'models.pt'));old=json.loads(z.read(path+'data.json'))
                v3=json.loads((a.v3_results/f'width{width}_seed{seed}_predictions.json').read_text())
                seen={tuple(r['atoms']) for rows in old.values() for r in rows}
                seen.update(tuple(r['atoms']) for split in ['reference','calibration','test'] for r in v3[split])
                prior=json.loads((a.prior_causal/f'width{width}_seed{seed}.json').read_text())
                seen.update(tuple(r['atoms']) for split in ['reference','calibration','test'] for r in prior[split])
                rng=np.random.default_rng(2026121800+seed)
                refrows=generate(a.nref,rng,seen,'answerable')
                cal=generate(a.ncal,rng,seen,'answerable')
                test=generate(a.ntest//2,rng,seen,'answerable')+generate(a.ntest//4,rng,seen,'ambiguous')+generate(a.ntest//4,rng,seen,'contradictory')
                rng.shuffle(test)
                l,e,_=batch_trace(w,xx(refrows));med=np.median(e,0)
                ref={'median':med,'dev_sorted':np.sort(np.abs(e-med),axis=0).transpose(1,0,2).copy(),'u_sorted':np.sort(uncertainty(l))}
                matrix=pd.read_csv(a.matrix,index_col=0).to_numpy(); C=policy(w,cal,ref,seed+100,matrix);T=policy(w,test,ref,seed+200,matrix);preds={}
                for mode,(l,s,dose) in T.items():
                    threshold=float(np.quantile(C[mode][1],.95,method='higher'))
                    row=dict(width=width,seed=seed,mode=mode,**evaluate(test,l,s,threshold),mean_precision=float(dose))
                    for cov in [.8,.85,.9,.95]:row[f'risk_at_{cov}']=selective(test,l,s,cov)
                    metrics.append(row);preds[mode]={'score':s.tolist(),'pred':l.argmax(1).tolist()}
                (a.out/f'width{width}_seed{seed}.json').write_text(json.dumps({'reference':refrows,'calibration':cal,'test':test,'predictions':preds}))
                print(width,seed,round(time.time()-start,2),flush=True)
    df=pd.DataFrame(metrics);df.to_csv(a.out/'metrics.csv',index=False)
    summary=df.groupby(['width','mode']).agg({c:['mean','std'] for c in df.columns if c not in ['width','seed','mode']});summary.to_csv(a.out/'summary.csv')
    rows=[]
    for width,d in df.groupby('width'):
        for metric in ['auroc','risk_at_0.85']:
            p=d.pivot(index='seed',columns='mode',values=metric)
            p['atlas_rot_mean']=p[['atlas_rot1','atlas_rot2','atlas_rot3']].mean(1)
            for base in ['off','uniform','atlas_rot_mean','local','confidence']:
                delta=p.atlas-p[base];h=t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
                rows.append(dict(width=width,metric=metric,comparison='atlas - '+base,mean=delta.mean(),lo=delta.mean()-h,hi=delta.mean()+h,n=len(delta)))
    pd.DataFrame(rows).to_csv(a.out/'paired.csv',index=False)
    print(df.groupby(['width','mode'])[['auroc','risk_at_0.85','mean_precision']].mean().to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior-causal',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--v3-results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--widths',type=int,nargs='+',default=[128,256]);p.add_argument('--nref',type=int,default=800);p.add_argument('--ncal',type=int,default=800);p.add_argument('--ntest',type=int,default=1200);a=p.parse_args();assert a.ntest%4==0;run(a)
