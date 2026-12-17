"""Official fixed split, no test tuning. Text-only input; no proof annotation features."""
from pathlib import Path
import argparse,json
import pandas as pd,numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score
def metrics(y,p,s,cal):
    bad=y<0;err=bad|(p!=y);th=np.quantile(cal,.95,method='higher');ab=s>th
    o=np.argsort(s,kind='stable')[:int(.85*len(y))]
    return dict(answerable_accuracy=float((p[~bad]==y[~bad]).mean()),auroc=float(roc_auc_score(bad,s)),auprc=float(average_precision_score(bad,s)),risk_at_85=float(err[o].mean()),coverage=float((~ab).mean()),bad_deferral=float(ab[bad].mean()),false_deferral=float(ab[~bad].mean()),three_way_accuracy=float(np.mean(np.where(ab,-1,p)==y)),threshold=float(th))
def inputs(d):return d.context+' [QUERY] '+d['query']
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    D={k:pd.read_csv(a.data/(k+'.csv.gz')) for k in ['train','val','reference','calibration','test']}
    tr=D['train'];clean=(tr.truth>=0).to_numpy();te=D['test'];ca=D['calibration'];ca=ca[ca.truth>=0]
    # Vocabulary is learned on clean train texts only, common between 2- and 3-class.
    vc=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,sublinear_tf=True)
    vq=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=8000,sublinear_tf=True)
    vc.fit(tr.loc[clean,'context']);vq.fit(tr.loc[clean,'query'])
    def transform(d):return hstack([vc.transform(d.context),vq.transform(d['query'])],format='csr')
    X=transform(tr);XT=transform(te);XC=transform(ca);results=[];preds={'id':te.id,'truth':te.truth,'group':te.group,'depth':te.depth}
    for mode in ['lr_binary_clean','lr_three_class_supervised']:
        mask=clean if mode=='lr_binary_clean' else np.ones(len(tr),bool)
        model=LogisticRegression(C=1,max_iter=300,solver='lbfgs').fit(X[mask],tr.truth[mask])
        pt=model.predict_proba(XT);pc=model.predict_proba(XC);ix=[list(model.classes_).index(i) for i in (0,1)]
        yp=np.argmax(pt[:,ix],axis=1)
        if mode=='lr_binary_clean':s=1-pt.max(1);cs=1-pc.max(1)
        else:
            j=list(model.classes_).index(-1);s=pt[:,j];cs=pc[:,j]
        row=dict(mode=mode,**metrics(te.truth.to_numpy(),yp,s,cs));row['native_three_class_accuracy']=float(accuracy_score(te.truth,model.predict(XT))) if mode!='lr_binary_clean' else None
        results.append(row);preds[mode+'_score']=s;preds[mode+'_pred']=yp
    pd.DataFrame(results).to_csv(a.out/'baseline_metrics.csv',index=False);pd.DataFrame(preds).to_csv(a.out/'baseline_predictions.csv.gz',index=False,compression='gzip');print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':main()
