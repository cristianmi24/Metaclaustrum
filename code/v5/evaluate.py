import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score,f1_score
def auc(y,s):
    return float(roc_auc_score(y,s)) if len(np.unique(y))==2 else float('nan')
def ap(y,s):
    return float(average_precision_score(y,s)) if len(np.unique(y))==2 else float('nan')
def metrics(y,p,threshold):
    bad=y>=2;score=p[:,2:].sum(1);pred=p[:,:2].argmax(1)
    err=bad|(pred!=y)
    order=np.argsort(score,kind='stable');take=order[:max(1,int(.85*len(y)))]
    abst=score>threshold;known=~bad
    result=dict(auroc=auc(bad,score),auprc=ap(bad,score),answerable_accuracy=float((pred[known]==y[known]).mean()) if known.any() else float('nan'),
        risk_at_85=float(err[take].mean()),aurc=float((np.cumsum(err[order])/np.arange(1,len(y)+1)).mean()),
        coverage=float((~abst).mean()),bad_deferral=float(abst[bad].mean()) if bad.any() else float('nan'),
        false_deferral=float(abst[known].mean()) if known.any() else float('nan'),threshold=float(threshold),
        native_accuracy=float(accuracy_score(y,p.argmax(1))),macro_f1=float(f1_score(y,p.argmax(1),labels=list(range(p.shape[1])),average='macro',zero_division=0)))
    if p.shape[1]==4:
        for i,k in [(2,'ambiguous'),(3,'contradictory')]:
            q=known|(y==i)
            result[k+'_auroc_vs_known']=auc(y[q]==i,score[q])
            result[k+'_one_vs_rest_auroc']=auc(y==i,p[:,i])
    return result
