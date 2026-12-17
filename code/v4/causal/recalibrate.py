"""Post-hoc redesign: frozen cortex, clean-only calibration, fresh disjoint systems.
Pure NumPy implementation of the supplied checkpoint, with allow-listed pickle loader.
No test data used for tuning; calibration thresholds pre-fixed at clean 95th percentile.
"""
import argparse, collections, io, json, pickle, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from dataset import generate

class Loader(pickle.Unpickler):
    def __init__(self, payload, archive, prefix):
        super().__init__(io.BytesIO(payload)); self.archive=archive;self.prefix=prefix
    def find_class(self,module,name):
        if (module,name)==('collections','OrderedDict'):return collections.OrderedDict
        if (module,name)==('torch','FloatStorage'):return np.float32
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return lambda storage,offset,size,stride,*_:np.ndarray(size,dtype=np.float32,buffer=storage,offset=offset*4,strides=tuple(x*4 for x in stride)).copy()
        raise ValueError(f'Unrecognized pickle global: {module}.{name}')
    def persistent_load(self,x):
        typ,dtype,key,location,size=x
        assert typ=='storage' and dtype==np.float32
        raw=self.archive.read(self.prefix+'data/'+str(key)); assert len(raw)==size*4
        return raw

def load_weights(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        p=next(n for n in z.namelist() if n.endswith('/data.pkl'))
        return Loader(z.read(p),z,p[:-len('data.pkl')]).load()['cortex']

def linear(x,w,p):return x@w[p+'.weight'].T+w[p+'.bias']
def ranks(x,ref):
    # Midpoint empirical CDF with smoothed endpoints.
    return (np.searchsorted(ref,x,side='right')+.5)/(len(ref)+1)
def uncertainty(logits):
    gap=np.abs(logits[:,0]-logits[:,1]);return 1/(1+np.exp(np.clip(gap,0,80)))

def trace(w,x,mode='off',ref=None):
    h=np.tanh(linear(x,w,'encoder'))
    s=[np.tanh(linear(h,w,f'init.{j}')) for j in range(8)]
    c=np.zeros((len(x),4),np.float32); traces=[]; controls=[]
    for k in range(6):
        control=c if mode=='local' else c[:,::-1] if mode=='reverse' else np.repeat(c.max(1,keepdims=True),4,1) if mode=='pooled' else np.zeros_like(c)
        p=np.exp(-np.repeat(control,2,axis=1)).astype(np.float32)
        controls.append(p)
        low=[h]+s[:-1]
        r=[a-linear(b,w,f'gen.{j}') for j,(a,b) in enumerate(zip(low,s))]
        grad=[]
        for j in range(8):
            g=-(r[j]*p[:,j:j+1])@w[f'gen.{j}.weight']
            g+=r[j+1]*p[:,j+1:j+2] if j<7 else s[-1]-w['prior']
            grad.append(g)
        s=[a-.22*g for a,g in zip(s,grad)]
        e=np.stack([np.mean(v*v,axis=1) for v in r],1).reshape(len(x),4,2).mean(2)
        e=np.log(np.maximum(e,1e-9));traces.append(e)
        if ref is not None:
            v=np.abs(e-ref['median'][k])
            q=np.stack([ranks(v[:,z],ref['dev_sorted'][k,:,z]) for z in range(4)],1)
            c=.5*c+.5*np.clip((q-.9)/.1,0,1).astype(np.float32)
    logits=linear(np.concatenate(s,1),w,'readout')
    return logits,np.stack(traces,1),np.stack(controls,1)

def batch_trace(w,x,mode='off',ref=None):
    chunks=[trace(w,x[i:i+128],mode,ref) for i in range(0,len(x),128)]
    return tuple(np.concatenate([v[j] for v in chunks],0) for j in range(3))
def xx(rows):return np.asarray([r['x'] for r in rows],dtype=np.float32)
def score(logits,e,ref):
    v=np.abs(e-ref['median'])
    q=np.stack([np.stack([ranks(v[:,k,z],ref['dev_sorted'][k,:,z]) for z in range(4)],1) for k in range(6)],1)
    a=q.mean((1,2))
    return ranks(uncertainty(logits),ref['u_sorted']),a
def evaluate(rows,logits,s,threshold):
    y=np.array([r['truth'] for r in rows]);bad=y<0;pred=logits.argmax(1);ab=s>threshold
    good=(pred==y)&~bad; accepted=~ab
    error=~good
    order=np.argsort(s,kind='stable')
    res=dict(accuracy=float(good[~bad].mean()),auroc=float(roc_auc_score(bad,s)),auprc=float(average_precision_score(bad,s)),coverage=float(accepted.mean()),risk=float(error[accepted].mean()),abstain_bad=float(ab[bad].mean()),false_abstention=float(ab[~bad].mean()),aurc=float(np.mean(np.cumsum(error[order])/np.arange(1,len(y)+1))))
    for k in ['ambiguous','contradictory']:
        mask=np.array([r['kind']==k for r in rows]);subset=mask|~bad
        res[k+'_auroc']=float(roc_auc_score(mask[subset],s[subset]))
        res[k+'_abstain']=float(ab[mask].mean())
    return res
def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    out=[];checks=[]
    with zipfile.ZipFile(a.archive) as z:
        for width in [128,256]:
            for seed in range(5):
                start=time.time();path=f'width{width}/seed{seed}/'
                w=load_weights(z.read(path+'models.pt'))
                old=json.loads(z.read(path+'data.json'))
                old_result=json.loads(z.read(path+'results.json'))
                # Verify NumPy reconstruction on the exact original test.
                logits,_,_=batch_trace(w,xx(old['test']))
                orig=np.array([r['truth_prediction'] for r in old_result['predictions']['off_4']])
                agree=float((logits.argmax(1)==orig).mean());assert agree>=.999,agree
                checks.append(dict(width=width,seed=seed,original_prediction_agreement=agree))
                seen={tuple(r['atoms']) for rows in old.values() for r in rows}
                rng=np.random.default_rng(20261217+seed)
                refrows=generate(a.nref,rng,seen,'answerable')
                cal=generate(a.ncal,rng,seen,'answerable')
                test=generate(a.ntest//2,rng,seen,'answerable')+generate(a.ntest//4,rng,seen,'ambiguous')+generate(a.ntest//4,rng,seen,'contradictory')
                rng.shuffle(test)
                l,e,_=batch_trace(w,xx(refrows))
                med=np.median(e,axis=0)
                ref={'median':med,'dev_sorted':np.sort(np.abs(e-med),axis=0).transpose(1,0,2).copy(),'u_sorted':np.sort(uncertainty(l))}
                preds={}
                for mode in ['off','local','pooled','reverse']:
                    cl,ce,cp=batch_trace(w,xx(cal),mode,ref)
                    tl,te,tp=batch_trace(w,xx(test),mode,ref)
                    cu,ca=score(cl,ce,ref);tu,ta=score(tl,te,ref)
                    variants=[('confidence',cu,tu),('residual',ca,ta),('fusion_off',(cu+ca)/2,(tu+ta)/2)] if mode=='off' else [('fusion_'+mode,(cu+ca)/2,(tu+ta)/2)]
                    for name,cs,ts in variants:
                        threshold=float(np.quantile(cs,.95,method='higher'))
                        row=dict(width=width,seed=seed,mode=name,**evaluate(test,tl,ts,threshold),threshold=threshold,mean_precision=float(tp.mean()),fraction_precision_below_09=float((tp<.9).mean()))
                        out.append(row)
                        preds[name]={'score':ts.tolist(),'pred':tl.argmax(1).tolist(),'abstain':(ts>threshold).tolist()}
                (a.out/f'width{width}_seed{seed}_predictions.json').write_text(json.dumps({'test':test,'predictions':preds,'reference':refrows,'calibration':cal}))
                print(width,seed,'agreement',agree,'seconds',round(time.time()-start,1),flush=True)
    pd.DataFrame(out).to_csv(a.out/'metrics.csv',index=False)
    pd.DataFrame(checks).to_csv(a.out/'checkpoint_verification.csv',index=False)
    print(pd.DataFrame(out).groupby(['width','mode'])[['accuracy','auroc','coverage','risk','abstain_bad','false_abstention','mean_precision']].mean().round(4).to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--nref',type=int,default=800);p.add_argument('--ncal',type=int,default=800);p.add_argument('--ntest',type=int,default=1000)
    a=p.parse_args();assert a.ntest%4==0;run(a)
