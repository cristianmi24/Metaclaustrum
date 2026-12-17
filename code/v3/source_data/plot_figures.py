"""Regenerate the scientific displays with the same source values.
Styling may differ slightly from archived manuscript images."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
p=Path(__file__).resolve().parent
out=p/'recreated_figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
modes=[['cortex_confidence','scalar_1','local_2','local_3','local_4','local_6','local_8'],['confidence','residual','fusion_off','fusion_local','fusion_pooled','fusion_reverse']]
labels=[['Confidence','Scalar','2 channels','3 channels','4 channels','6 channels','8 channels'],['Confidence','Residual','Fusion / off','Fusion / local','Fusion / pooled','Fusion / reverse']]
for k,ax in enumerate(axs):
 d=pd.read_csv(p/f'Figure_2{"ab"[k]}_summary.csv')
 for w,c,offset in [(128,'#247989',-.10),(256,'#b46632',.10)]:
  s=d[d.width==w].set_index('mode').loc[modes[k]]
  ax.errorbar(s['mean'],np.arange(len(s))+offset,xerr=s['std'],fmt='o',capsize=3,color=c,label=f'Width {w}')
 ax.axvline(.5,ls='--',color='gray');ax.set_yticks(range(len(labels[k])),labels[k]);ax.invert_yaxis();ax.set_xlabel('AUROC');ax.set_title(['a  Original monitor','b  Recalibrated monitor'][k],loc='left',fontweight='bold')
axs[0].legend(frameon=False);fig.savefig(out/'monitor_results.png',dpi=300);plt.close(fig)
a=pd.read_csv(p/'Figure_3a.csv');b=pd.read_csv(p/'Figure_3b.csv');fig,axs=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
ax=axs[0];ax.barh(a.injection_area,a.L_fraction,color='#247989',label='L prefix');ax.barh(a.injection_area,a.R_fraction,left=a.L_fraction,color='#d89448',label='R prefix');ax.invert_yaxis();ax.set_xlabel('Fraction of observed records');ax.set_title('a  Top 12 target labels by count',loc='left',fontweight='bold');ax.legend(frameon=False)
ax=axs[1];ax.barh(b.category,b.cell_records,color=['#247989','#888888']);ax.invert_yaxis();ax.set_xlabel('Cell records');ax.set_title('b  Exact metadata linkage',loc='left',fontweight='bold')
for i,c in enumerate(b.cell_records):ax.text(c,i,f'  {int(c):,}',va='center')
ax.set_xlim(0,max(b.cell_records)*1.2);fig.savefig(out/'atlas_results.png',dpi=300);plt.close(fig)
# Schematic: no empirical source data.
fig,ax=plt.subplots(figsize=(12,4.4));ax.set(xlim=(0,12),ylim=(0,4.4));ax.axis('off')
boxes=[(0.2,1.4,2,1,'Boolean\nconstraints'),(2.65,1.4,2.1,1,'Frozen cortical\ninference'),(5.2,2.7,2.1,.8,'Confidence\nrank'),(5.2,.4,2.1,.8,'Two-sided\nresidual rank'),(7.9,1.4,1.6,1,'Fusion\nscore'),(10,1.4,1.7,1,'Answer /\ndefer')]
for x,y,w,h,t in boxes:
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',ec='#344b56',fc='#e5eeef'));ax.text(x+w/2,y+h/2,t,ha='center',va='center')
for a,b in [((2.2,1.9),(2.65,1.9)),((4.75,2),(5.2,3.1)),((4.75,1.8),(5.2,.8)),((7.3,3.1),(7.9,2.1)),((7.3,.8),(7.9,1.7)),((9.5,1.9),(10,1.9))]:
 ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#344b56'))
ax.annotate('Optional feedback',xy=(3.7,1.4),xytext=(6.2,.12),ha='center',arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-.25',color='#b46632'))
ax.set_title('Clean reference + separate clean threshold calibration',fontweight='bold');fig.savefig(out/'architecture.png',dpi=300,bbox_inches='tight');plt.close(fig)
