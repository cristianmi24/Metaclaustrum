from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_LEFT
import pandas as pd,json
from xml.sax.saxutils import escape
R=Path(__file__).resolve().parents[1];S=R/'submission'
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyScientific',fontName='Times-Roman',fontSize=10.5,leading=14,spaceAfter=8))
styles.add(ParagraphStyle(name='TableText',fontName='Helvetica',fontSize=8.5,leading=10))
styles.add(ParagraphStyle(name='TableHead',fontName='Helvetica-Bold',fontSize=8.5,leading=10,textColor=colors.white))
styles['Title'].fontName='Helvetica-Bold';styles['Title'].fontSize=18;styles['Title'].leading=22
styles['Heading2'].fontSize=13;styles['Heading2'].leading=16
def p(s):return Paragraph(s,styles['BodyScientific'])
def h(s):return Paragraph(s,styles['Heading2'])
def tab(head,rows,widths=None):
 data=[[Paragraph(escape(str(x)),styles['TableHead']) for x in head]]+[[Paragraph(escape(str(x)),styles['TableText']) for x in row] for row in rows]
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#253D49')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F2F5F6')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#BCC7CA'))]))
 return t
def footer(c,d):
 c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#52636B'));c.drawString(45,26,'Metaclaustrum V3  |  Supplementary Information');c.drawRightString(A4[0]-45,26,str(d.page))
def fmt(v):return f'{v:.4f}'
story=[Paragraph('Supplementary Information',styles['Title']),p('<b>Calibrating predictive-coding monitors for selective inference reveals limits of claustrum-inspired zonal control</b>'),p('Manuel Caro and Ana Otalvaro'),Spacer(1,8),h('Supplementary Table 1. Original scale and robustness results')]
old=pd.read_csv(R/'original_full_results/metrics_by_seed.csv')
x=old[old['mode'].isin(['cortex_confidence','transformer_confidence','local_4','pooled_4','shuffled_4','off_4','local_4_noise_0.4'])].groupby(['width','mode'])[['answerable_accuracy','auroc','coverage','false_abstention']].mean().reset_index()
story +=[tab(['Width','Mode','Accuracy','AUROC','Coverage','False deferral'],[[int(r.width),r['mode'],*[fmt(r[k]) for k in ['answerable_accuracy','auroc','coverage','false_abstention']]] for _,r in x.iterrows()],[44,151,74,74,78,84]),p('Mean across five seeds per width. Results come from the original scaled benchmark. False deferral is conditional on answerable systems; accuracy is measured before abstention. The noisy condition adds Gaussian noise with sigma = 0.4.'),PageBreak(),h('Supplementary Table 2. Seed-level recalibration contrasts')]
new=pd.read_csv(R/'computational/results/metrics.csv')
x=new.pivot(index=['width','seed'],columns='mode',values='auroc').reset_index()
story +=[tab(['Width','Seed','Confidence','Local fusion','Feedback off','Local - confidence'],[[int(r.width),int(r.seed),fmt(r.confidence),fmt(r.fusion_local),fmt(r.fusion_off),fmt(r.fusion_local-r.confidence)] for _,r in x.iterrows()],[46,42,100,100,100,117]),p('Fresh disjoint test sets, 1,000 systems per seed. These are paired comparisons on the same examples within each width and seed, not independent individual predictions.'),h('Supplementary Table 3. Paired AUROC differences')]
x=pd.read_csv(R/'computational/results/paired_auroc_deltas.csv');story +=[tab(['Width','Contrast','Mean difference','95% interval lower','Upper'],[[int(r.width),r.comparison,fmt(r.mean_delta),fmt(r.lower),fmt(r.upper)] for _,r in x.iterrows()],[46,187,93,93,86]),p('Descriptive paired t intervals with four degrees of freedom, unadjusted for multiple comparisons. No benefit over feedback-off was established.'),PageBreak(),h('Supplementary Table 4. Original macaque region-label counts')]
a=pd.read_csv(R/'biological/macaque/results/injection_by_region_counts.csv',index_col=0)
story += [tab(['Raw region label','Record count'],[[k,f'{v:,}'] for k,v in a.sum().items()],[350,155]),p('The 13 labels are kept as recorded, including capitalization and spelling variants. They are not 13 validated anatomical compartments. Counts are retrograde-labelled cell records, not necessarily unique neurons. The full joint matrix and deduplication sensitivity analysis are in the companion data files.'),h('Metadata audit'),p('191,478 records; 189,896 exact injection-ID matches and 1,582 unmatched. 97 of 99 observed injection identifiers matched metadata. Of 5,226 slice-cell files, 2,487 were nonempty. The primary analysis retains 22 within-slice exact duplicate signatures. The published projection zones cannot be assigned with the supplied export.'),PageBreak(),h('Supplementary Note: reproduction protocol'),p('<b>1. Environment.</b> Install the pinned CPU dependencies in requirements-reproduction.txt. The original GPU run used the archived configuration and supplied T4 checkpoints. Re-training from scratch was not repeated.'),p('<b>2. Computational analysis.</b> Run computational/recalibrate.py with the full scaled-run archive in inputs/. This reconstructs the original feedback-off predictions, generates fresh canonical-disjoint reference, calibration and test data, and evaluates the six score variants with frozen weights.'),p('<b>3. Biological analysis.</b> Run biological/macaque/build_matrix.py on the supplied reduced cellular ZIP and injection_sites_info.csv. This reaggregates exact identifiers and retains spelling variants. The original multi-gigabyte all-cells archive is not included; see its SHA-256 and source DOI in the audit.'),p('<b>4. Verification.</b> Run checks/verify.py. A second execution in the tested environment exactly reproduced all 60 metric rows, all ten prediction JSONs and all nine anatomical CSV tables. The archived verification JSON and execution logs substantiate this result.'),p('<b>5. Source data.</b> Run source_data/build_source_data.py. Panel-level numerical inputs and per-seed values are supplied in CSV. Figure 1 is a schematic, defined by the Methods and evaluator.'),p('<b>6. Availability and limits.</b> The private archive contains trained weights and sufficient input for the frozen evaluation and reduced-cell reaggregation. External redistribution of anatomical files requires confirming source terms. Independent full GPU retraining, independent external benchmarks and anatomical registration to four zones remain outstanding. No public repository DOI has yet been minted.')]
SimpleDocTemplate(str(S/'Metaclaustrum_V3_Supplementary_Information.pdf'),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=45,bottomMargin=45).build(story,onFirstPage=footer,onLaterPages=footer)
# Convert draft letter to separate PDF, preserving draft status.
lines=(S/'Cover_letter_draft.md').read_text().strip().split('\n\n')
SimpleDocTemplate(str(S/'Cover_letter_draft.pdf'),pagesize=A4,leftMargin=58,rightMargin=58,topMargin=55,bottomMargin=55).build([Paragraph('Cover letter — author review required',styles['Title'])]+[p(escape(line).replace('\n','<br/>')) for line in lines])
