from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
r=Path(__file__).resolve().parent
a=pd.read_csv(r/'atlas/results/official_psz_glutamatergic_proportions.csv',index_col=0)
b=pd.read_csv(r/'atlas/results/reconstructed_cluster_mean_iou.csv',index_col=0)
fig,ax=plt.subplots(2,1,figsize=(11,7),gridspec_kw={'height_ratios':[1,1.3]},constrained_layout=True)
im=ax[0].imshow(a*100,cmap='viridis',aspect='auto');ax[0].set_yticks(range(4),a.index);ax[0].set_xticks(range(22),[x.replace('GLUT/','') for x in a.columns],rotation=60,ha='right',fontsize=8);ax[0].set_title('a   Official PSZ composition (Table S6)',loc='left',fontweight='bold');fig.colorbar(im,ax=ax[0],label='Published proportion (%)')
im=ax[1].imshow(b,cmap='Blues',vmin=0,vmax=.6)
for i in range(4):
 for j in range(4):ax[1].text(j,i,f'{b.iloc[i,j]:.2f}',ha='center',va='center',color='white' if b.iloc[i,j]>.36 else 'black')
ax[1].set_xticks(range(4),b.columns);ax[1].set_yticks(range(4),b.index);ax[1].set_title('b   Reconstructed mean spatial IoU (not synaptic weights)',loc='left',fontweight='bold');fig.colorbar(im,ax=ax[1],label='Mean IoU')
fig.savefig(r/'figures/official_psz_composition_and_iou.png',dpi=250);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,folder,modes,ttl in [(axs[0],'results',['confidence','off','uniform','local','yoked','shift1','shift2','shift3'],'a  Dose-matched intervention'),(axs[1],'atlas_results',['confidence','off','uniform','local','atlas','atlas_rot1','atlas_rot2','atlas_rot3'],'b  Atlas-overlap prior')]:
 d=pd.read_csv(r/'causal'/folder/'metrics.csv');d=d[d.width==256]
 for i,mode in enumerate(modes):
  v=d[d['mode']==mode].auroc.to_numpy();ax.errorbar(v.mean(),i,xerr=v.std(ddof=1),fmt='o',color='#146a78' if mode in ['local','atlas'] else '#666666',capsize=3);ax.scatter(v,np.full(len(v),i),s=9,alpha=.6,color='#555555')
 ax.set_yticks(range(len(modes)),modes);ax.invert_yaxis();ax.set_xlabel('AUROC (mean ± sample SD)');ax.set_title(ttl,loc='left',fontweight='bold');ax.spines[['right','top']].set_visible(False)
fig.savefig(r/'figures/causal_tests.png',dpi=250);plt.close(fig)
