from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl,matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.lines import Line2D
BASE=Path(__file__).resolve().parents[1]; R=BASE/'results'; F=BASE/'manuscript/figures';F.mkdir(parents=True,exist_ok=True)
V4=BASE/'code/v4' if (BASE/'code/v4').exists() else Path('v4')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.labelsize':7,'axes.titlesize':8,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65})
B='#0072B2';O='#D55E00';G='#009E73';P='#7656A8';GRAY='#72777D';D='#202B35';L='#EAF2F5'
def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig(F/f'{name}.{ext}',dpi=600 if ext=='png' else 300,facecolor='white')
    plt.close(fig)
def tag(ax,t):ax.text(-.13,1.05,t,transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')
def panel(ax,t,title):ax.set_title(title,loc='left',pad=9);tag(ax,t)
def rect(ax,x,y,w,h,t,fc='white',ec=GRAY,fs=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.015,rounding_size=.035',facecolor=fc,edgecolor=ec,linewidth=.7));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=D)
def arr(ax,x,y,u,v,c=GRAY):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7,color=c,linewidth=.8,shrinkA=1,shrinkB=1))
# Intro schematic: editorial, vector, compact landscape; artwork represents concepts only.
fig=plt.figure(figsize=(7.05,4.45));gs=fig.add_gridspec(2,2,width_ratios=[1,1.12],height_ratios=[1,1],left=.065,right=.985,top=.92,bottom=.06,hspace=.39,wspace=.20)
ax=fig.add_subplot(gs[0,0]);ax.set(xlim=(-.025,1.025),ylim=(0,1));ax.axis('off');panel(ax,'a','Biological motivation')
verts=[(.08,.44),(.02,.72),(.20,.90),(.42,.87),(.59,.80),(.67,.63),(.64,.43),(.48,.25),(.25,.24),(.08,.44)]
codes=[MPath.MOVETO]+[MPath.CURVE3]*8+[MPath.CLOSEPOLY]
ax.add_patch(PathPatch(MPath(verts,codes),fc='#DCE6EA',ec=GRAY,lw=.9))
for x,y in [(.19,.64),(.32,.75),(.43,.60),(.32,.46),(.51,.47)]:
 ax.plot([x-.055,x,x+.045],[y+.035,y-.035,y+.02],color='#A2B0B6',lw=.7)
ax.plot([.35,.42,.47,.50],[.32,.40,.53,.60],color=O,lw=4,solid_capstyle='round')
ax.annotate('Claustrum\n(schematic)',xy=(.44,.48),xytext=(.04,.13),arrowprops=dict(arrowstyle='-',lw=.7,color=O),fontsize=7,color=D)
M=pd.read_csv(V4/'atlas/results/exploratory_doubly_stochastic_routing.csv',index_col=0).values
ia=ax.inset_axes([.72,.30,.25,.42]);ia.imshow(M,cmap='Blues',vmin=0,vmax=.75);ia.set_xticks([]);ia.set_yticks([]);[s.set_visible(False) for s in ia.spines.values()]
ax.text(.845,.22,'Overlap-derived\nprior',ha='center',va='top',fontsize=6.5)
arr(ax,.64,.55,.72,.55)
ax=fig.add_subplot(gs[0,1]);ax.set(xlim=(-.025,1.025),ylim=(0,1));ax.axis('off');panel(ax,'b','Separate three kinds of evidence')
for y,t,c,lab in [(.69,'x = 0',B,'Unique: x = 0'),(.40,'y = 0',G,'Ambiguous: x free'),(.11,'x = 0, y = 0, x XOR y = 1',O,'Contradiction: no solution')]:
 rect(ax,.01,y,.51,.18,t,fc='#F4F7F8',ec=c,fs=6.5);arr(ax,.53,y+.09,.61,y+.09,c);rect(ax,.62,y,.37,.18,lab,fc='white',ec=c,fs=6.5)
ax.text(.01,.96,'Query x (Boolean constraints)',fontsize=7,color=D,va='top')
ax=fig.add_subplot(gs[1,0]);ax.set(xlim=(-.025,1.025),ylim=(0,1));ax.axis('off');panel(ax,'c','Testable computational mechanism')
rect(ax,.02,.67,.30,.22,'Graph or\ntext encoder',fc=L,ec=B);arr(ax,.33,.78,.45,.78,B)
for i,(x,y) in enumerate([(.46,.86),(.66,.86),(.46,.58),(.66,.58)]):
 ax.add_patch(Circle((x,y),.067,fc='#E1F0F8',ec=B,lw=.9))
 for u,v in [(.46,.86),(.66,.86),(.46,.58),(.66,.58)]:
  if (x,y)!=(u,v):ax.plot([x,u],[y,v],color='#849FAA',lw=.55,zorder=0)
ax.text(.56,.43,'4 evidence slots',ha='center',fontsize=6.5);arr(ax,.74,.73,.82,.73,B);rect(ax,.82,.59,.16,.27,'Class\nscore',fc='#F6E8DF',ec=O,fs=6)
rect(ax,.02,.08,.40,.20,'Uniform / permuted / off',fc='white',ec=GRAY,fs=6.3);arr(ax,.42,.18,.57,.55,GRAY);ax.text(.58,.10,'Adaptive or fixed\nrouting',ha='left',fontsize=6.5)
ax=fig.add_subplot(gs[1,1]);ax.set(xlim=(-.025,1.025),ylim=(0,1));ax.axis('off');panel(ax,'d','Falsify the topology hypothesis')
rect(ax,.03,.66,.43,.23,'Boolean graphs\nIID · longer · flip',fc='#E1F0F8',ec=B);rect(ax,.54,.66,.43,.23,'ProofWriter\n20,030 queries',fc='#E4F3ED',ec=G)
arr(ax,.245,.65,.245,.43,B);arr(ax,.755,.65,.755,.43,G)
rect(ax,.05,.22,.90,.20,'Matched controls: detection + selective risk',fc='white',ec=GRAY,fs=6.8)
arr(ax,.50,.22,.50,.11);ax.text(.50,.025,'Does atlas routing add value beyond generic routing?',ha='center',fontsize=6.5,fontweight='bold')
save(fig,'Fig1_concept')
# Historical results plus overlap matrix.
fig,axs=plt.subplots(1,3,figsize=(7.05,2.55),gridspec_kw={'width_ratios':[1.2,1.25,1]},layout=None)
fig.subplots_adjust(left=.18,right=.96,bottom=.22,top=.80,wspace=.58)
a=axs[0];panel(a,'a','Clean-only monitor');names=['Confidence','Recurrent 4 ch.','Fusion local','Fusion off'];vals=[.732,.435,.755,.755];a.barh(range(4),vals,color=[GRAY,O,B,GRAY],height=.58);a.set_yticks(range(4),names);a.invert_yaxis();a.axvline(.5,color='black',ls='--',lw=.6);a.set_xlim(0,1);a.set_xlabel('AUROC')
a=axs[1];panel(a,'b','Macaque audit');a.barh([0,1],[189896,1582],color=[B,O],height=.55);a.set_yticks([0,1],['Matched','Unmatched']);a.invert_yaxis();a.set_xlabel('Cell records');a.ticklabel_format(axis='x',style='sci',scilimits=(3,3));a.text(189896,0,' 99.17%',va='center',ha='right',color='white',fontsize=6)
a=axs[2];panel(a,'c','Mixing prior');im=a.imshow(M,cmap='Blues',vmin=0,vmax=.75)
for i in range(4):
 for j in range(4):a.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',color='white' if M[i,j]>.38 else D,fontsize=6)
a.set_xticks(range(4),['2','4','1','3']);a.set_yticks(range(4),['2','4','1','3']);a.set_xlabel('PSZ-like cluster');a.set_ylabel('PSZ-like cluster')
save(fig,'Fig2_history')
S=pd.read_csv(R/'synthetic/metrics.csv');SB=pd.read_csv(R/'synthetic_baselines/metrics.csv');E=pd.read_csv(R/'external/metrics.csv');DB=pd.read_csv(R/'deberta_supervised/metrics.csv');S=pd.concat([S,SB])
modes=['logistic','extra_trees','off','uniform_adaptive','atlas_static','atlas_adaptive'];labs=['Logistic','ExtraTrees','Off','Uniform adaptive','Atlas static','Atlas adaptive'];colors=[GRAY,GRAY,GRAY,G,P,B]
def pointrows(ax,data,split,metric,ms=modes,labels=labs,cs=colors):
 for i,(m,col) in enumerate(zip(ms,cs)):
  vals=data[(data.split==split)&(data['mode']==m)][metric].dropna().values
  ax.scatter(vals,np.full(len(vals),i)+np.linspace(-.11,.11,len(vals)),s=9,color=col,alpha=.48,linewidths=0)
  ax.plot(vals.mean(),i,'D',ms=4,color=col)
 ax.set_yticks(range(len(ms)),labels);ax.invert_yaxis()
fig,axs=plt.subplots(1,2,figsize=(7.05,2.85));fig.subplots_adjust(left=.22,right=.98,bottom=.21,top=.82,wspace=.32)
for a,split,letter,title in zip(axs,['test','ood'],['a','b'],['Held-out graphs','Longer graphs (OOD)']):
 panel(a,letter,title);pointrows(a,S,split,'auroc');a.axvline(.5,ls='--',color=GRAY,lw=.6);a.set_xlim(.48,1.02);a.set_xlabel('Unknown / inconsistent AUROC')
axs[1].set_yticklabels([])
save(fig,'Fig3_synthetic')
fig,axs=plt.subplots(1,2,figsize=(7.05,2.95),gridspec_kw={'width_ratios':[1.4,1]});fig.subplots_adjust(left=.25,right=.98,bottom=.21,top=.82,wspace=.37)
a=axs[0];panel(a,'a','ProofWriter benchmark');ms=['off','uniform_adaptive','atlas_static','atlas_adaptive'];labels=['Frozen, off','Frozen, uniform','Frozen, atlas static','Frozen, atlas adaptive']
for i,(m,c) in enumerate(zip(ms,[GRAY,G,P,B])):
 x=E[(E.split=='test')&(E['mode']==m)].auroc; a.scatter(x,np.full(len(x),i)+np.linspace(-.10,.10,len(x)),s=12,color=c,alpha=.55);a.plot(x.mean(),i,'D',ms=4,color=c)
x=DB.auroc.to_numpy();a.scatter(x,np.full(3,4)+np.linspace(-.1,.1,3),color=O,s=16);a.plot(x.mean(),4,'D',color=O,ms=5)
a.set_yticks(range(5),labels+['Fine-tuned DeBERTa']);a.invert_yaxis();a.set_xlim(.48,1);a.axvline(.5,color=GRAY,ls='--',lw=.7);a.set_xlabel('Unknown AUROC')
a=axs[1];panel(a,'b','Depth-stratified');dd=E[(E['mode']=='atlas_adaptive')&E.split.str.contains('depth')].copy();dd['depth']=dd.split.str.extract(r'(\d+)$').astype(int);dd=dd[dd.depth<=5];g=dd.groupby('depth').auroc
a.errorbar(g.mean().index,g.mean(),yerr=g.std(),marker='o',color=B,ms=4,lw=1,capsize=2);a.axhline(.5,color=GRAY,ls='--',lw=.7);a.set(ylim=(.15,.78),xlabel='Supplied depth annotation',ylabel='Unknown AUROC',xticks=range(6))
save(fig,'Fig4_external')
fig,axs=plt.subplots(1,2,figsize=(7.05,3.05),sharey=True);fig.subplots_adjust(left=.28,right=.97,bottom=.21,top=.82,wspace=.34)
keys=['uniform_adaptive','atlas_static','atlas_perm1_adaptive','atlas_perm2_adaptive','off','atlas_adaptive__inference_off','atlas_adaptive__inference_uniform_adaptive']
lbl=['Uniform adaptive','Atlas static','Atlas permutation 1','Atlas permutation 2','Off (retrained)','Off (inference)','Uniform (inference)']
for a,task,split,letter,title in zip(axs,['synthetic','external'],['ood','test'],['a','b'],['Longer graphs','ProofWriter']):
 panel(a,letter,title);df=pd.read_csv(R/task/'paired_seed_contrasts.csv');df=df[(df.split==split)&(df.metric=='auroc')].set_index('control').loc[keys]
 for j,r in enumerate(df.itertuples()):
  c=B if j==0 else GRAY;a.errorbar(r.difference*1000,j,xerr=[[1000*(r.difference-r.seed_ci_low)],[1000*(r.seed_ci_high-r.difference)]],fmt='o',color=c,ms=4,capsize=2,lw=.9)
 a.axvline(0,color=O,ls='--',lw=.8);a.set_yticks(range(len(keys)),lbl);a.set_ylim(6.6,-.6);a.set_xlabel('Atlas minus control (AUROC × 1,000)')
 axs[1].tick_params(labelleft=False)
save(fig,'Fig5_specificity')
