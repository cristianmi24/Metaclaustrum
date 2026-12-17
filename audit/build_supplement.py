from pathlib import Path
import pandas as pd, numpy as np
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_LEFT
BASE=Path(__file__).resolve().parents[1]; R=BASE/'results';M=BASE/'manuscript';SD=BASE/'source_data';SD.mkdir(exist_ok=True)
styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='Note',fontName='Helvetica',fontSize=9,leading=12,spaceAfter=8))
story=[]
def h(text):story.append(Paragraph(text,styles['Heading2']))
def p(text):story.append(Paragraph(text,styles['Note']))
def t(df,widths=None):
 rows=[list(df.columns)]+[[str(v) for v in r] for r in df.itertuples(index=False,name=None)]
 rows=[[Paragraph(str(v).replace('&','&amp;'),styles['Note']) for v in row] for row in rows]
 tab=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT');tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E5EDF0')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#64737D')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#CCD4D8')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),2)]));story.append(tab);story.append(Spacer(1,10))
story.append(Paragraph('Supplementary Information',styles['Title']))
p('Separating learned uncertainty detection from claustrum-inspired routing in selective reasoning — Manuel Caro and Ana Otalvaro')
h('Supplementary Table 1 | Supervised synthetic benchmark')
p('Mean (sample standard deviation) across five initializations on the same test examples. Unknown AUROC combines ambiguous and contradictory categories. Full arm-level and seed-level metrics are in the accompanying source data. Logistic regression is deterministic.')
s=pd.concat([pd.read_csv(R/'synthetic/metrics.csv'),pd.read_csv(R/'synthetic_baselines/metrics.csv')]);arms=['off','uniform_static','uniform_adaptive','atlas_static','atlas_adaptive','atlas_perm1_adaptive','atlas_perm2_adaptive','logistic','extra_trees']
names=['Off','Uniform static','Uniform adaptive','Atlas static','Atlas adaptive','Atlas perm. 1','Atlas perm. 2','Logistic','ExtraTrees']
def fmt(x):return f'{x.mean():.4f} ({x.std():.4f})'
for split in ['test','ood','counterfactual']:
 p('<b>'+split.upper()+'</b>')
 q=s[s.split==split];rows=[]
 for arm,name in zip(arms,names):
  a=q[q['mode']==arm];rows.append([name,fmt(a.auroc),fmt(a.contradictory_one_vs_rest_auroc),fmt(a.native_accuracy),fmt(a.risk_at_85)])
 t(pd.DataFrame(rows,columns=['Mode','AUROC','Contradiction AUROC','Native accuracy','Risk at 85%']),[110,89,97,89,90])
 if split!='counterfactual':story.append(PageBreak())
story.append(PageBreak());h('Supplementary Table 2 | External benchmark')
e=pd.read_csv(R/'external/metrics.csv');d=e[e.split=='test'];rows=[]
for arm,name in zip(arms[:7],names[:7]):
 a=d[d['mode']==arm];rows.append([name,fmt(a.auroc),fmt(a.native_accuracy),fmt(a.answerable_accuracy),fmt(a.risk_at_85)])
t(pd.DataFrame(rows,columns=['Mode','Unknown AUROC','Native accuracy','Known accuracy','Risk at 85%']),[110,90,94,90,91])
p('Fine-tuned DeBERTa: three seeds with same label budget but larger trainable capacity.')
db=pd.read_csv(R/'deberta_supervised/metrics.csv')
t(db[['seed','auroc','native_three_class_accuracy','answerable_accuracy','risk_at_85']].round(4).rename(columns={'seed':'Seed','auroc':'AUROC','native_three_class_accuracy':'Native accuracy','answerable_accuracy':'Known accuracy','risk_at_85':'Risk at 85%'}),[65,96,105,111,98])
story.append(PageBreak());h('Supplementary Table 3 | Primary paired contrasts')
rows=[]
import json
for task in ['synthetic','external']:
 c=json.loads((R/task/'primary_cluster_bootstrap.json').read_text());z=pd.read_csv(R/task/'paired_seed_contrasts.csv');r=z[z.primary==True].iloc[0]
 rows.append([task,c['groups'],f"{c['mean_paired_auc_difference']:.6f}",f"[{r.seed_ci_low:.6f}, {r.seed_ci_high:.6f}]",f"[{c['cluster_bootstrap_ci95'][0]:.6f}, {c['cluster_bootstrap_ci95'][1]:.6f}]"])
t(pd.DataFrame(rows,columns=['Task','Groups','Difference','Paired seed 95% CI','Cluster 95% CI']),[75,52,78,134,136])
p('Primary contrast: atlas-adaptive minus uniform-adaptive AUROC. Five paired seeds. Cluster bootstrap: 300 resamples conditional on fitted models. Seed intervals are descriptive. Secondary contrasts are exploratory and not adjusted for multiple comparisons.')
h('Supplementary Table 4 | Counterfactual pair performance')
c=pd.read_csv(R/'synthetic/counterfactual_pairs.csv');g=c.groupby('mode').mean(numeric_only=True).loc[arms[:7]]
rows=[[nm,f'{g.loc[arm,"both_correct"]:.4f}',f'{g.loc[arm,"changed_pair_both_correct"]:.4f}',f'{g.loc[arm,"unchanged_prediction_stability"]:.4f}'] for arm,nm in zip(arms[:7],names[:7])]
t(pd.DataFrame(rows,columns=['Mode','Both correct','Both correct if class changed','Stable if class unchanged']),[125,100,125,125])
p('3,000 pairs, of which 1,358 changed true class. The paired stress set is dependent on the IID test. Means across five seeds.')
h('Reproduction and audit')
p('The 630 V5 routing and baseline metric rows were recomputed from predictions and calibration; the three DeBERTa AUROC, AUPRC and thresholds were also verified. The package includes hashes, per-example results and full contrasts. External cached feature tensors and final trained weights were not exported in the result archives; recreate using the notebooks or retrieve the originals from Drive.')
for name,df in [('Fig3_synthetic_and_baselines',s),('Fig4_external',e),('Fig4_deberta',db),('Fig5_synthetic_contrasts',pd.read_csv(R/'synthetic/paired_seed_contrasts.csv')),('Fig5_external_contrasts',pd.read_csv(R/'external/paired_seed_contrasts.csv')),('Counterfactual_pairs',c)]:df.to_csv(SD/(name+'.csv'),index=False)
def foot(canvas,doc):
 canvas.setFont('Helvetica',8);canvas.drawRightString(A4[0]-35,25,str(doc.page))
doc=SimpleDocTemplate(str(M/'Metaclaustrum_V5_Supplementary_Information.pdf'),pagesize=A4,leftMargin=36,rightMargin=36,topMargin=38,bottomMargin=40)
doc.build(story,onFirstPage=foot,onLaterPages=foot)
