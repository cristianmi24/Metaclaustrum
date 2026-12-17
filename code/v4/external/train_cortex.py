"""External benchmark retraining, five seeds, fixed feature encoder, clean-only labels."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,copy,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'causal'))
from model import Cortex
from recalibrate import batch_trace,uncertainty
from atlas_replay import policy
from baseline import metrics

def features(d):
    tr=d['train']; clean=tr.truth>=0
    vc=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,sublinear_tf=True).fit(tr.loc[clean,'context'])
    vq=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=8000,sublinear_tf=True).fit(tr.loc[clean,'query'])
    def mat(x):return hstack([vc.transform(x.context),vq.transform(x['query'])],format='csr')
    svd=TruncatedSVD(n_components=128,random_state=0).fit(mat(tr.loc[clean]))
    scaler=StandardScaler().fit(svd.transform(mat(tr.loc[clean])))
    def f(x):return scaler.transform(svd.transform(mat(x))).clip(-5,5).astype(np.float32)
    return {k:f(x) for k,x in d.items()},(vc,vq,svd,scaler)
def rows(d,x):
    return [{'x':v,'truth':int(y),'kind':'ambiguous' if y<0 else 'answerable'} for v,y in zip(x,d.truth)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]);p.add_argument('--epochs',type=int,default=20);p.add_argument('--width',type=int,default=128);p.add_argument('--batch',type=int,default=256);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    D={k:pd.read_csv(a.data/(k+'.csv.gz')) for k in ['train','val','reference','calibration','test']}
    X,transform=features(D);import joblib;joblib.dump(transform,a.out/'feature_pipeline.joblib')
    M=pd.read_csv(a.matrix,index_col=0).to_numpy(); dev='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    def clean(k):
        m=(D[k].truth>=0).to_numpy();return X[k][m],D[k].truth.to_numpy()[m]
    tx,ty=clean('train');vx,vy=clean('val');rx,ry=clean('reference');cx,cy=clean('calibration')
    calrows=rows(D['calibration'][D['calibration'].truth>=0],cx);testrows=rows(D['test'],X['test'])
    metrics_rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);np.random.seed(seed);start=time.time()
        model=Cortex(128,width=a.width,layers=8).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.002)
        dl=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty)),batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
        best=float('inf');state=None;patience=0;history=[]
        for epoch in range(a.epochs):
            model.train()
            for b,y in dl:
                b=b.to(dev);y=y.to(dev);opt.zero_grad();l,_,energy=model(b);loss=nn.functional.cross_entropy(l,y)+.025*energy;loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            model.eval();vals=[]
            with torch.no_grad():
                for b,y in DataLoader(TensorDataset(torch.from_numpy(vx),torch.from_numpy(vy)),batch_size=a.batch):
                    l,_,_=model(b.to(dev));vals.append((nn.functional.cross_entropy(l,y.to(dev),reduction='sum').item(),len(y)))
            v=sum(x for x,n in vals)/sum(n for x,n in vals);history.append(v)
            if v<best:best=v;state=copy.deepcopy(model.state_dict());patience=0
            else:patience+=1
            if patience>=4:break
        assert state is not None;model.load_state_dict(state);torch.save(state,a.out/f'cortex_seed{seed}.pt')
        w={k:v.detach().cpu().numpy() for k,v in state.items()}
        l,e,_=batch_trace(w,rx);med=np.median(e,0);ref={'median':med,'dev_sorted':np.sort(np.abs(e-med),axis=0).transpose(1,0,2).copy(),'u_sorted':np.sort(uncertainty(l))}
        # PyTorch -> NumPy agreement check on reference inputs.
        with torch.no_grad(): actual=model(torch.from_numpy(rx[:128]).to(dev))[0].cpu().numpy()
        assert np.allclose(l[:128],actual,atol=1e-4,rtol=1e-4),float(np.max(np.abs(l[:128]-actual)))
        C=policy(w,calrows,ref,seed+100,M);T=policy(w,testrows,ref,seed+200,M)
        preds={'id':D['test'].id,'group':D['test'].group,'truth':D['test'].truth,'depth':D['test'].depth}
        for mode,(l,s,dose) in T.items():
            y=D['test'].truth.to_numpy();yp=l.argmax(1)
            row=dict(seed=seed,mode=mode,**metrics(y,yp,s,C[mode][1]),mean_precision=float(dose))
            for depth in sorted(D['test'].depth.unique()):
                mask=D['test'].depth.to_numpy()==depth
                if len(np.unique(y[mask]<0))==2:row[f'auroc_depth_{depth}']=float(roc_auc_score(y[mask]<0,s[mask]))
            metrics_rows.append(row);preds[mode+'_score']=s;preds[mode+'_pred']=yp
        pd.DataFrame(preds).to_csv(a.out/f'predictions_seed{seed}.csv.gz',index=False,compression='gzip')
        (a.out/f'run_seed{seed}.json').write_text(json.dumps({'validation_loss':history,'seconds':time.time()-start,'device':dev,'parameters':sum(p.numel() for p in model.parameters()),'seed':seed}))
        pd.DataFrame(metrics_rows).to_csv(a.out/'metrics.csv',index=False)
        print(seed,'finished',round(time.time()-start),flush=True)
    pd.DataFrame(metrics_rows).groupby('mode').mean(numeric_only=True).to_csv(a.out/'summary.csv')
if __name__=='__main__':main()
