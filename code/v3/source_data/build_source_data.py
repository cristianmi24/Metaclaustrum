"""Generate exact plotted tables and descriptive statistics from archived inputs."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
import json
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'source_data'
def write(df,name): df.to_csv(OUT/name,index=False)
old=pd.read_csv(ROOT/'original_full_results/metrics_by_seed.csv')
new=pd.read_csv(ROOT/'computational/results/metrics.csv')
old_modes=['cortex_confidence','scalar_1','local_2','local_3','local_4','local_6','local_8']
new_modes=['confidence','residual','fusion_off','fusion_local','fusion_pooled','fusion_reverse']
for panel,d,modes in [('a',old,old_modes),('b',new,new_modes)]:
 d=d[d['mode'].isin(modes)].copy()
 write(d[['width','seed','mode','auroc']],f'Figure_2{panel}_individual.csv')
 write(d.groupby(['width','mode'],sort=False).auroc.agg(['mean','std','count']).reset_index(),f'Figure_2{panel}_summary.csv')
write(old[old['mode'].isin(old_modes+['transformer_confidence'])].groupby(['width','mode'])[['answerable_accuracy','auroc']].mean().reset_index(),'Table_1.csv')
write(new[new.width==256].groupby('mode')[['accuracy','auroc','abstain_bad','false_abstention','coverage']].mean().reset_index(),'Table_2.csv')
matrix=pd.read_csv(ROOT/'biological/macaque/results/target_area_by_region_matched_counts.csv',index_col=0)
l=matrix.filter(regex='^[Ll]-').sum(axis=1);r=matrix.filter(regex='^R-').sum(axis=1)
a=pd.DataFrame(dict(L_prefix=l,R_prefix=r,total=l+r));a['L_fraction']=l/a.total;a['R_fraction']=r/a.total
assert a.total.sum()==189896
write(a.sort_values('total',ascending=False).head(12).reset_index(),'Figure_3a.csv')
audit=json.loads((ROOT/'biological/macaque/results/audit.json').read_text())
write(pd.DataFrame({'category':['Matched IDs','Unmatched IDs'],'cell_records':[audit['matched_cell_records'],audit['unmatched_cell_records']]}),'Figure_3b.csv')
# All original and redesigned metrics already shipped in corresponding source CSVs.
print('Source data regenerated.')
