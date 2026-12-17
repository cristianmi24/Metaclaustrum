"""Predeclared contrasts. Seed CIs are descriptive, conditional on fixed test split."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score
PAIRS=[('atlas_adaptive','uniform_adaptive'),('atlas_adaptive','atlas_static'),('atlas_adaptive','atlas_perm1_adaptive'),('atlas_adaptive','atlas_perm2_adaptive'),('atlas_adaptive','off'),('atlas_adaptive','atlas_adaptive__inference_off'),('atlas_adaptive','atlas_adaptive__inference_uniform_adaptive')]
def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=300);a=p.parse_args()
    f=a.results/'metrics.csv';d=pd.read_csv(f)
    cols=[c for c in ['auroc','auprc','answerable_accuracy','risk_at_85','aurc','native_accuracy','macro_f1','ambiguous_one_vs_rest_auroc','contradictory_one_vs_rest_auroc','contradictory_auroc_vs_known'] if c in d]
    d.groupby(['split','mode'])[cols].agg(['mean','std','count']).to_csv(a.results/'summary.csv')
    rows=[];rng=np.random.default_rng(9122026)
    for split in [s for s in ['test','ood','counterfactual'] if s in d.split.unique()]:
        for metric in ['auroc','risk_at_85']+(['contradictory_one_vs_rest_auroc'] if 'contradictory_one_vs_rest_auroc' in d else []):
            z=d[d.split==split].pivot(index='seed',columns='mode',values=metric)
            for m,b in PAIRS:
                if not {m,b}<=set(z):continue
                diff=(z[m]-z[b]).dropna();n=len(diff)
                se=diff.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
                half=t.ppf(.975,n-1)*se if n>1 else np.nan
                rows.append(dict(split=split,metric=metric,model=m,control=b,n=n,difference=diff.mean(),seed_ci_low=diff.mean()-half,seed_ci_high=diff.mean()+half,primary=(metric=='auroc' and m=='atlas_adaptive' and b=='uniform_adaptive' and split==('ood' if 'ood' in d.split.unique() else 'test'))))
    pd.DataFrame(rows).to_csv(a.results/'paired_seed_contrasts.csv',index=False)
    # Paired cluster bootstrap, one primary contrast, mean across seed-specific AUC differences.
    split='ood' if 'ood' in d.split.unique() else 'test';m,b=PAIRS[0]
    pairs=[];ref=None
    for seed in sorted(d.seed.unique()):
        pp=[]
        for arm in [m,b]:
            f=a.results/f'seed{seed}'/arm/(split+'_predictions.csv.gz')
            if not f.exists():break
            df=pd.read_csv(f).sort_values('id').reset_index(drop=True)
            if ref is None:ref=df[['id','group','truth']].copy()
            assert ref.equals(df[['id','group','truth']])
            pp.append(df[[c for c in df if c.startswith('p') and c[1:].isdigit() and int(c[1:])>=2]].sum(1).values)
        if len(pp)==2:pairs.append(pp)
    if pairs:
        y=ref.truth.to_numpy()>=2
        idx=list(ref.groupby('group',sort=True).indices.values());n=len(idx);dist=[]
        for _ in range(a.bootstrap):
            take=np.concatenate([idx[j] for j in rng.integers(0,n,n)])
            if len(np.unique(y[take]))<2:continue
            dist.append(np.mean([roc_auc_score(y[take],p[take])-roc_auc_score(y[take],q[take]) for p,q in pairs]))
        report=dict(split=split,model=m,control=b,groups=n,seeds=len(pairs),replicates=len(dist),mean_paired_auc_difference=float(np.mean([roc_auc_score(y,p)-roc_auc_score(y,q) for p,q in pairs])),cluster_bootstrap_ci95=np.quantile(dist,[.025,.975]).tolist(),interpretation='Conditional on fitted seeds; group resampling accounts for within-theory dependence; not a training-population CI.')
        (a.results/'primary_cluster_bootstrap.json').write_text(json.dumps(report,indent=2));print(report)
    if 'counterfactual' in d.split.unique():
        transitions=[]
        for folder in a.results.glob('seed*/*'):
            f=folder/'test_predictions.csv.gz';g=folder/'counterfactual_predictions.csv.gz'
            if not f.exists() or not g.exists():continue
            df=pd.read_csv(f);cf=pd.read_csv(g)
            columns=['group','truth']+[c for c in df if c.startswith('p') and c[1:].isdigit()]
            pair=df[columns].merge(cf[columns],on='group',suffixes=('_original','_changed'),validate='one_to_one')
            probs=[c for c in columns if c.startswith('p')]
            old=pair[[c+'_original' for c in probs]].values.argmax(1);new=pair[[c+'_changed' for c in probs]].values.argmax(1)
            yo=pair.truth_original.values;yn=pair.truth_changed.values;changed=yo!=yn
            transitions.append(dict(seed=int(folder.parent.name[4:]),mode=folder.name,n=len(pair),label_changed=int(changed.sum()),both_correct=float(((old==yo)&(new==yn)).mean()),changed_pair_both_correct=float(((old==yo)&(new==yn))[changed].mean()) if changed.any() else np.nan,unchanged_prediction_stability=float((old==new)[~changed].mean()) if (~changed).any() else np.nan))
        if transitions:pd.DataFrame(transitions).to_csv(a.results/'counterfactual_pairs.csv',index=False)
    print('Analysis complete',a.results)
if __name__=='__main__':main()
