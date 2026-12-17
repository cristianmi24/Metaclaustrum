from pathlib import Path
import json,numpy as np,pandas as pd,zipfile
R=Path(__file__).resolve().parent
with zipfile.ZipFile(R/'inputs/full_7e37e1dd6af9_resultados.zip') as z:
 for w in [128,256]:
  for i in range(5):
   old=json.loads(z.read(f'width{w}/seed{i}/data.json'));seen={tuple(r['atoms']) for rs in old.values() for r in rs}
   for d in [json.loads((R/'inputs/v3_results'/f'width{w}_seed{i}_predictions.json').read_text()),json.loads((R/'causal/results'/f'width{w}_seed{i}.json').read_text()),json.loads((R/'causal/atlas_results'/f'width{w}_seed{i}.json').read_text())]:
    for k in ['reference','calibration','test']:
     ks={tuple(r['atoms']) for r in d[k]};assert len(ks)==len(d[k]) and not ks&seen;seen.update(ks)
for f in ['results','atlas_results']:
 df=pd.read_csv(R/'causal'/f/'metrics.csv')
 assert len(df)==80
 for _,g in df.groupby(['width','seed']):
  v=g[~g['mode'].isin(['off','confidence'])].mean_precision
  assert np.ptp(v)<1e-6,(f,v)
p=pd.read_csv(R/'atlas/results/official_psz_glutamatergic_proportions.csv',index_col=0)
q=pd.read_excel(R/'atlas/Table_S6.xlsx',sheet_name=1,header=1,index_col=0).loc[p.index]
assert p.shape==(4,22) and np.allclose(p,q)
d={k:pd.read_csv(R/'external/data'/f'{k}.csv.gz') for k in ['train','val','reference','calibration','test']}
assert len(d['test'])==20030
assert all(not set(a.group)&set(b.group) for i,a in enumerate(d.values()) for b in list(d.values())[i+1:])
print('PASS — 10 sets per frozen experiment: canonical disjointness, equal dose, exact official PSZ proportions, and external theory-disjoint groups.')
