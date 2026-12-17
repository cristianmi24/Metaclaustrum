"""Extract actual PSZ molecular proportions and independently cluster published IoU.
Clustering is a reconstruction, not exact original PSZ geometry or author labels."""
from pathlib import Path
import pandas as pd,numpy as np,json,re,hashlib
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
R=Path(__file__).resolve().parent; O=R/'results';O.mkdir(exist_ok=True)
D=pd.read_excel(R/'Table_S6.xlsx',sheet_name=0,header=1,index_col=0)
assert D.shape==(156,156) and D.index.equals(D.columns) and np.allclose(D,D.T)
assert np.allclose(np.diag(D),1) and D.min().min()>=0 and D.max().max()<=1
C=pd.read_excel(R/'Table_S6.xlsx',sheet_name=1,header=1,index_col=0)
P=C.loc[['PSZ1','PSZ2','PSZ3','PSZ4']]
assert P.shape==(4,22) and P.notna().all().all()
P.to_csv(O/'official_psz_glutamatergic_proportions.csv')
# Paper says Seaborn hierarchical clustering of similarity matrix, defaults average/euclidean.
Z=linkage(D.to_numpy(),method='average',metric='euclidean')
labels=fcluster(Z,4,criterion='maxclust')
anchor=['9/46d(21)','V1c(68)','ENTO(101)','F1(117)']
anchor_map={int(labels[D.index.get_loc(x)]):f'PSZ{i+1}_like' for i,x in enumerate(anchor)}
assert len(anchor_map)==4
names=np.array([anchor_map[x] for x in labels])
S4=pd.read_excel(R/'Table_S4.xlsx',header=1)
ids=np.array([int(re.search(r'\((\d+)\)$',i).group(1)) for i in D.index])
assign=pd.DataFrame({'published_DZ_label':D.index,'Injection ID':ids,'reconstructed_cluster':names})
assign=assign.merge(S4,on='Injection ID',how='left',validate='one_to_one')
assert assign['Monkey ID'].notna().all()
assign.to_csv(O/'reconstructed_injection_clusters.csv',index=False)
order=[f'PSZ{i}_like' for i in range(1,5)]
A=np.array([[D.to_numpy()[np.ix_(names==g,names==h)].mean() for h in order] for g in order])
# Remove the trivial self-IoU=1 from diagonal means; use cross-injection overlap.
for i,g in enumerate(order):
 sub=D.to_numpy()[np.ix_(names==g,names==g)];A[i,i]=(sub.sum()-len(sub))/(len(sub)*(len(sub)-1))
pd.DataFrame(A,index=order,columns=order).to_csv(O/'reconstructed_cluster_mean_iou.csv')
area=pd.crosstab(assign['Injection Areas'],assign['reconstructed_cluster']).reindex(columns=order,fill_value=0)
area.to_csv(O/'area_by_reconstructed_cluster_injection_counts.csv')
sensitivity={}
for method,mode in [('average','1-IoU'),('complete','profile'),('ward','profile')]:
 v=squareform(1-D.to_numpy(),checks=False) if mode=='1-IoU' else D.to_numpy()
 k=fcluster(linkage(v,method=method),4,criterion='maxclust')
 sensitivity[method+'_'+mode]=float(adjusted_rand_score(labels,k))
# Exploratory similarity prior, not directed connectivity. Map by heuristic model hierarchy.
perm=[1,3,0,2] # PSZ2,PSZ4,PSZ1,PSZ3 (conceptual sensory-to-associative ordering)
B=A[np.ix_(perm,perm)].copy()
for _ in range(100):
 B=B/B.sum(1,keepdims=True);B=B/B.sum(0,keepdims=True)
assert np.allclose(B.sum(0),1) and np.allclose(B.sum(1),1)
pd.DataFrame(B,index=[order[i] for i in perm],columns=[order[i] for i in perm]).to_csv(O/'exploratory_doubly_stochastic_routing.csv')
report={'primary_doi':'10.1016/j.cell.2025.02.037','source_url':'https://ars.els-cdn.com/content/image/1-s2.0-S0092867425002739-mmc6.xlsx','sha256':hashlib.sha256((R/'Table_S6.xlsx').read_bytes()).hexdigest(),'official_psz_rows':4,'official_glutamatergic_columns':22,'published_iou_shape':[156,156],'cluster_counts':assign.reconstructed_cluster.value_counts().to_dict(),'unique_monkeys':int(assign['Monkey ID'].nunique()),'anchors':dict(zip(order,anchor)),'sensitivity_ari':sensitivity,'caution':'Original official molecular values; cluster assignment reconstructed using default average Euclidean profiles and anchored by article target examples. Not official pointwise zone masks; labels are heuristic, membership may differ from original. Mean IoU is spatial overlap, not synaptic connectivity. Matrix for exploratory mixing only.'}
(O/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(pd.DataFrame(A,index=order,columns=order))
