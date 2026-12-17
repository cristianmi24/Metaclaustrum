"""Simple non-routing classifiers under the same supervised labels and splits."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from evaluate import metrics
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    D={};X={};Y={};i,j=np.triu_indices(8,k=1)
    for k in ['train','val','calibration','test','ood','counterfactual']:
        D[k]=pd.read_csv(a.data/(k+'.csv.gz'));z=np.load(a.data/(k+'.npz'));Y[k]=z['y']
        X[k]=np.concatenate([z['nodes'].reshape(len(Y[k]),-1),z['edges'][:,i,j,:].reshape(len(Y[k]),-1)],axis=1)
    rows=[]
    for s in a.seeds:
        for name,model in [('logistic',LogisticRegression(max_iter=500,random_state=s)),('extra_trees',ExtraTreesClassifier(n_estimators=200,min_samples_leaf=2,random_state=s,n_jobs=2))]:
            out=a.out/f'seed{s}'/name;out.mkdir(exist_ok=True,parents=True)
            if (out/'DONE.json').exists() and (out/'metrics.csv').exists():
                rows.append(pd.read_csv(out/'metrics.csv'));continue
            model.fit(X['train'],Y['train']);assert np.array_equal(model.classes_,np.arange(4))
            pc=model.predict_proba(X['calibration']);th=np.quantile(pc[Y['calibration']<2,2:].sum(1),.95,method='higher');res=[]
            for k in ['calibration','test','ood','counterfactual']:
                pp=model.predict_proba(X[k]);frame=D[k].copy()
                for idx in range(4):frame[f'p{idx}']=pp[:,idx]
                frame.to_csv(out/(k+'_predictions.csv.gz'),index=False)
                if k!='calibration':res.append(dict(seed=s,mode=name,split=k,**metrics(Y[k],pp,th)))
            pd.DataFrame(res).to_csv(out/'metrics.csv',index=False);rows.append(pd.DataFrame(res));(out/'DONE.json').write_text(json.dumps({'seed':s,'model':name}));print(s,name,flush=True)
    pd.concat(rows,ignore_index=True).to_csv(a.out/'metrics.csv',index=False)
if __name__=='__main__':main()
