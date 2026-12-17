"""Build manuscript and figures from verified run artifacts; no hardcoded V2 scores."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
base=Path(__file__).resolve().parent.parent; work=base/'manuscript'; figs=work/'figures';figs.mkdir(exist_ok=True)
s=json.loads((base/'results/v2/summary.json').read_text()); agg=s['aggregate']; b=json.loads((base/'results/biology_offline.json').read_text())['results'];shift=json.loads((base/'results/v2/shift.json').read_text())
lat=json.loads((base/'results/v2/latency.json').read_text())
def lf(k):
    a=[r['ms'][k]['median'] for r in lat['records']];return f'{np.mean(a):.3f} ± {np.std(a,ddof=1):.3f}'
def val(k,m):return agg[k][m]['mean']
def sd(k,m):return agg[k][m]['sd']
def fmt(k,m):return f'{val(k,m):.3f} ± {sd(k,m):.3f}'
def sf(m):return f"{np.mean([r['metrics'][m] for r in shift]):.3f} ± {np.std([r['metrics'][m] for r in shift],ddof=1):.3f}"
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'figure.dpi':160})
fig,ax=plt.subplots(figsize=(7.1,2.5));ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off')
def box(x,y,w,h,title,sub,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',facecolor=color,edgecolor='#39566a',linewidth=1));ax.text(x+w/2,y+h*.64,title,ha='center',va='center',fontsize=9,weight='bold');ax.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=7)
def arrow(x,y,a,b):ax.annotate('',xy=(a,b),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#39566a','lw':1.3})
box(.2,2.7,2.25,1.25,'Constraint system','42 atoms + query','#eaf2f8')
box(3,2.7,2.65,1.25,'Cortical hierarchy','8 levels; interlevel errors','#eaf2f8')
box(6.4,2.7,2.4,1.25,'Readout','True / False','#eaf2f8')
box(9.45,2.7,2.25,1.25,'Decision','Respond or abstain','#f7ede0')
box(3,.45,2.65,1.35,'Zonal R-VAE','1, 2, 4 or 8 channels','#dfefe9')
box(6.4,.45,2.4,1.35,'Leaky brake','Calibrated on clean cases','#dfefe9')
arrow(2.45,3.32,3,3.32);arrow(5.65,3.32,6.4,3.32);arrow(8.8,3.32,9.45,3.32);arrow(4.32,2.7,4.32,1.8);arrow(5.65,1.12,6.4,1.12);arrow(7.6,1.8,5.4,2.7);arrow(8.8,1.12,10.5,2.7)
ax.text(6.5,2.1,'precision feedback',fontsize=7,color='#39566a');fig.tight_layout(pad=.1);fig.savefig(figs/'architecture.png',bbox_inches='tight',dpi=240);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(7.1,5.2),layout='constrained')
ax=axs[0,0];names=['Density','Log density'];xx=np.arange(2)
for i,(suffix,label,col) in enumerate([('uncentered','Uncentred','#527a96'),('centered','Centred','#53a18a')]):
    ys=[100*b[k+'_'+suffix]['share'] for k in ('raw','log1p')];ax.bar(xx+(i-.5)*.32,ys,.32,label=label,color=col)
ax.set_xticks(xx,names);ax.set_ylim(0,100);ax.set_ylabel('Top-three share (%)');ax.legend(frameon=False,fontsize=8);ax.set_title('a  Projection analysis',loc='left',weight='bold')
ks=['scalar_1','local_2','local_4','local_8','pooled_4','shuffled_4','cortex_confidence','transformer_confidence'];labels=['1','2 local','4 local','8 local','4 pooled','4 reversed','Cortex conf.','Transformer conf.']
ax=axs[0,1];y=np.arange(len(ks));ax.errorbar([val(k,'auroc') for k in ks],y,xerr=[sd(k,'auroc') for k in ks],fmt='o',color='#416d86',capsize=2);ax.set_yticks(y,labels);ax.invert_yaxis();ax.axvline(.5,ls='--',color='gray',lw=1);ax.set_xlim(.30,.75);ax.set_xlabel('AUROC (mean ± s.d.)');ax.set_title('b  Endogenous detection',loc='left',weight='bold')
ax=axs[1,0];kk=['local_2','local_4','local_8','cortex_confidence','transformer_confidence'];ll=['2 local','4 local','8 local','Cortex conf.','Transformer conf.'];xx=np.arange(len(kk));ax.bar(xx-.17,[val(k,'abstain_unanswerable')*100 for k in kk],.34,color='#53a18a',label='Unanswerable');ax.bar(xx+.17,[val(k,'false_abstention')*100 for k in kk],.34,color='#bc7954',label='Answerable');ax.set_xticks(xx,ll,rotation=28,ha='right');ax.set_ylabel('Abstention (%)');ax.legend(frameon=False,fontsize=8);ax.set_title('c  Correct and false deferral',loc='left',weight='bold')
ax=axs[1,1];noise=[0,.1,.2,.4,.8];nk=['local_4']+[f'local_4_noise_{v}' for v in noise[1:]]
ax.errorbar(noise,[val(k,'auroc') for k in nk],yerr=[sd(k,'auroc') for k in nk],marker='o',color='#416d86',label='AUROC');ax.plot(noise,[val(k,'coverage') for k in nk],marker='s',color='#bc7954',label='Coverage');ax.axhline(.5,ls='--',color='gray',lw=1);ax.set_ylim(0,1.03);ax.set_xlabel('Feature noise σ');ax.legend(frameon=False,fontsize=8);ax.set_title('d  Perturbation stress test',loc='left',weight='bold')
fig.savefig(figs/'results.png',dpi=240);plt.close(fig)
def table():
    ks=['cortex_confidence','transformer_confidence','scalar_1','local_2','local_4','local_8','pooled_4','shuffled_4','off_4']
    labels=['Cortex confidence','Transformer confidence','Scalar (1)','Local (2)','Local (4)','Local (8)','Pooled (4)','Reversed (4)','Brake off (4)']
    return '\n'.join('| '+lab+' | '+' | '.join(f'{val(k,m):.3f}' for m in ['answerable_accuracy','auroc','aurc','coverage','selective_risk','abstain_unanswerable','false_abstention'])+' |' for lab,k in zip(labels,ks))
abstract=f"""Biologically inspired inference requires separating anatomical motivation from computational evidence. We audited cortico-claustral assumptions using archived mouse and macaque atlas data and redesigned a predictive-coding prototype after identifying invalid answer-index supervision and an overwritten classification loss. In a mouse projection-density matrix, three components captured {100*b['raw_uncentered']['share']:.1f}% of uncentred magnitude and {100*b['raw_centered']['share']:.1f}% after centring. A corrected hierarchical network with recurrent monitoring was trained on answerable Boolean constraint systems and tested on mixed, disjoint systems across three seeds. Four-channel local feedback achieved an abstention-detection AUROC of {val('local_4','auroc'):.3f}, deferring {100*val('local_4','abstain_unanswerable'):.1f}% of unanswerable and {100*val('local_4','false_abstention'):.1f}% of answerable cases. Pooled and reversed routing produced nearly identical scores; structural shift degraded discrimination. These findings establish an operational abstention pathway but do not establish a specific advantage of claustral zoning or general-purpose metacognition."""
body=r"""
Adaptive inference can trade the coverage of predictions against the risk of answering incorrectly [1]. Predictive coding provides a framework for using internal prediction errors to update a representation [2]. The corticoclaustral predictive coding (CPCC) proposal [3] further hypothesizes that a low-dimensional monitor can detect unresolved inference and suppress a response. Empirical work supports involvement of the claustrum in cortical inhibition and cognitive control [4–6], and macaque spatial transcriptomics and tracing identify four projection-selective zones [7]. These observations motivate parallel control channels but do not establish their computational semantics or a biological abstention threshold.

We distinguish three questions: whether the anatomical measurements constrain the architecture; whether an internally driven controller can abstain without stimulus-dependent intervention; and whether distributing feedback by zone improves selective prediction. The preceding prototype provided an informative negative result, but its training and evaluation implementation confounded this interpretation. Here we preserve the archived run, correct the confounds, and evaluate an eight-level, four-channel (and variable-channel) computational prototype on finite, exactly labelled constraint systems. The purpose is a controlled mechanistic test, not a claim of language-model hallucination reduction.

![**Fig. 1 | Revised computational architecture.** Structured constraints and a query enter a differentiable cortical hierarchy. Each zonal recurrent variational head tracks interlevel reconstruction errors. A leaky integrator sends local or pooled precision feedback; the brake and substantive classification are separate.](figures/architecture.png){width=95%}

# Results

## Measurement dependence of the anatomical audit

In the archived Allen Mouse Brain Connectivity Atlas [8] dataset, 185 cortical injection experiments selected for claustral projections were represented by 838 whole-brain targets. In the original analysis, the top-three squared-singular-value share varied from 58.30% for projection density to 60.12% for log-transformed density and 96.50% for injection-normalized projection volume. The latter value is an archived result; the volume matrix and raw API cache were not included in the export. Our new offline computation on the density matrix independently recovered the raw and log-density shares and extended the analysis to column centring (Fig. 2a; Table 1). The substantial change on centring and transformation limits a universal low-rank interpretation. Row bootstrap intervals are descriptive and do not establish biological population uncertainty.

| Matrix | Uncentred share | Centred share |
|:---|---:|---:|
| Raw density | BIO_RAW_U | BIO_RAW_C |
| log(1 + density) | BIO_LOG_U | BIO_LOG_C |

**Table 1 | Density-matrix sensitivity.** Top-three share, with row-bootstrap percentile intervals in brackets; 100 resamples with replacement, seed 42. Centred values use column mean subtraction. Nested target structures and injection dependence remain.

In the archived Allen Mouse Brain Atlas [9] expression audit, claustrum-to-insula and claustrum-to-striatum ratios were 1.07 and 1.49 for *Gnao1*, and 0.88 and 3.40 for *Oprk1*. The corresponding comparisons use only three and two available gene datasets, respectively. Grid-level analyses gave a different pattern and voxel-level tests cannot be interpreted as independent biological replicates. Transcript-associated signal does not identify receptor abundance or inhibitory kinetics. We consequently do not set the new computational threshold from transcript ratios.

The macaque publication describes 227,750 nuclei, 48 transcriptomic cell types and four projection-selective zones [7]. The supplied local export contains 653,912 spatial observations from 44 left-hemisphere sections of one animal, a catalogue of 48 types and tracing records from four injections. Its missing zone assignments prevent construction of a verified anatomical routing matrix. The tested layer-to-channel groupings are therefore engineering perturbations, not mapped macaque pathways.

## Why the earlier benchmark did not isolate metacognition

The archived V1 trials reported $H_E=0.750\pm0.022$ at approximately 1.227 estimated GFLOPs per item, versus $0.746\pm0.009$ and 0.011 GFLOPs for a compact Transformer. The execution summary reported no controlled abstention; the nine stored representative brake traces, rather than all per-item decisions, are available for direct inspection. These outcomes cannot be interpreted as a decisive falsification of CPCC.

Inspection of the supplied Python source established four confounds. First, a dictionary expansion replaced the combined classification and hub loss with the hub loss. Second, the readout was asked to predict a randomly permuted answer index from question text alone. Regeneration of the 250 training examples for each seed gave just six distinct prompts, each associated with multiple answer indices. Third, the settling states were detached and the training loss did not establish an effective supervised gradient path through the cortical hierarchy. Fourth, the stopping statistic divided the maximum gradient by essentially itself. These defects motivated a new, explicit implementation rather than numerical adjustment of the abstention threshold on test data.

## The revised controller abstains, but zonal routing is not yet supported

In V2, supervised learning uses the semantic answer class, with displayed choice index derived from the presented true/false choice order. The finite constraint system determines whether the query is uniquely answerable, ambiguous or contradictory. Abstention is a separate action; it is never included among the substantive training labels. Each seed contains 2,400 unique answerable training systems, 300 validation systems, 300 independent clean calibration systems and 600 mixed test systems (300 answerable, 150 ambiguous, 150 contradictory). No identical canonical constraint set crosses splits. The model reads a multi-hot constraint vector and query indicators, not oracle output.

All five software tests passed, including equivalence between the explicit local gradient and automatic differentiation, gradient flow through each learnable cortical parameter, disjoint system splits, exact labels and a synthetic brake activation test. The latter is a unit test of the mechanism, not a behavioural result. On held-out answerable cases, the shared cortex achieved ACC and the compact Transformer achieved TFACC (chance 0.5 for balanced random guessing). This shows modest task competence; it does not imply reliable reasoning.

The four-channel local controller achieved AUROC, with AUPRC and AURC. It abstained on TRUEABST of unanswerable cases and FALSEABST of answerable cases. Coverage was COVER; selective risk was RISK. Unlike the earlier prototype, the threshold is crossed on held-out synthetic test cases without category boosts, but most unanswerable cases were still answered. At the tested operating point, local, pooled and reverse-ordered four-channel routing were nearly indistinguishable (Table 2, Fig. 2b,c). Two-channel and confidence-based competitors had comparable discrimination. An eight-channel model provided no clear improvement. With the monitor active but feedback and gate disabled, the full-coverage risk was OFFRISK. The observed reduction in risk at lower coverage cannot establish superiority over an alternative at equal coverage.

| Architecture | Acc. | AUROC | AURC | Cov. | Risk | Abst. U | Abst. A |
|:---|---:|---:|---:|---:|---:|---:|---:|
TABLE_ROWS

**Table 2 | Comparison across the three seeds.** Means of answerable accuracy, detection AUROC, risk–coverage area (AURC), coverage, selective risk, abstention on unanswerable (U) and answerable (A) cases. AUROC is computed on fixed-horizon monitor scores and AURC on corresponding fixed-horizon readouts. Coverage and selective risk use actual logical decisions; the off condition reports diagnostic scores but disables abstention. Per-seed values and sample standard deviations are archived. Parameter counts: cortex 40,802; Transformer 38,738; four-channel model 44,874. No matched-compute superiority is claimed.

![**Fig. 2 | Anatomical sensitivity and computational diagnostics.** a, Fraction of projection-density matrix magnitude captured by three components. b, Detection AUROC on the mixed constraint benchmark; error bars are sample standard deviations across three seeds, the dashed line is chance. c, Deferral on unanswerable and answerable cases. d, Gaussian feature perturbations; standard deviations are shown for AUROC.](figures/results.png){width=97%}

## Generalization and computation remain unresolved

Gaussian perturbations of the input vector with standard deviations 0.1, 0.2, 0.4 and 0.8 were evaluated with frozen models and calibration (Fig. 2d). At 0.8, the local four-channel controller achieved an AUROC of NOISE_AUROC, with coverage NOISE_COV and false abstention NOISE_FALSE. Thus large input deviations caused broad rejection rather than reliable failure discrimination. A separate structural-shift evaluation used 400 novel systems per seed with 13–15 constraints, outside the training range of 3–12: half were answerable and half contradictory. The frozen four-channel controller achieved an AUROC of SHIFT_AUROC and false abstention SHIFT_FALSE. This added result limits any claim of generalization; the shift does not represent natural-language or clinical uncertainty.

The four-channel controller executed STEPS logical updates on average (maximum six). The evaluation is batched and masks inactive states; it still evaluates the full batch at each step. Logical step reduction is therefore not a measurement of actual compute savings. A separate CPU microbenchmark, using 80 identical test inputs per seed after warm-up, found mean per-seed median single-item latencies of LAT_LOCAL ms for local four-channel feedback, LAT_CORTEX ms for the cortex alone and LAT_TF ms for the compact Transformer. The software executes the full six-step loop even after logical halt; these elapsed times are environment-specific, not matched-compute FLOPs or energy. No efficiency advantage is claimed.

# Discussion

The biological analysis and the software audit delimit what claustrum-inspired design can presently support. The anatomical evidence establishes heterogeneity and potential circuit control, whereas the dimensionality and transcript comparisons depend on assay and matrix definitions. The four-channel design is a plausible architectural hypothesis, not an identified functional mapping. A calibrated controller that can cross its threshold under internal errors is a necessary step, but it is not enough to demonstrate metacognition. In particular, the nearly identical local and pooled outcomes undermine an attribution of improved performance to spatially specific feedback.

The V2 experiment is a mechanistic control study on a deliberately limited Boolean domain. It addresses invalid training and evaluation in the earlier implementation, but it is not a replication of the original manuscript's large-scale benchmark [3]. The new class space, architecture, dataset, stopping rule and metric differ from V1, so the results should not be presented as a before–after improvement on the same benchmark. Only three independent training seeds were assessed. We report descriptive standard deviations and do not claim statistical significance; paired comparisons with more seeds and task families are needed. The structured feature encoder also bypasses natural-language understanding. Additional matched parameter and compute controls, external task families, larger-scale training, anatomical zone assignments and physiology-informed perturbations would be necessary for stronger claims.

We conclude that the revised implementation demonstrates a functioning internally driven deferral pathway under controlled conditions, yet its low discrimination, strong shift sensitivity and lack of a routing-specific advantage leave the general claim of claustrum-inspired metacognitive governance unestablished.

# Methods

## Atlas data and offline decomposition

The earlier Allen public API procedure retained 185 non-failed cortical injection experiments with claustral projection volume at least 0.01 mm³, inferred injection areas from injection unionizes, and populated bilateral target profiles using maximum available values with missing entries set to zero. The matrix labelled `allen_humano` in the archived package is the mouse projection-density matrix, as established by its acquisition process. V2 reads the provided 185 × 838 density matrix without downloading data. For any matrix $X$, we report $q_3=\sum_{i=1}^3\sigma_i^2/\sum_i\sigma_i^2$. For centred analysis, each target column is mean-subtracted before SVD. Row bootstrap samples 185 experiment rows with replacement for 100 repetitions using seed 42; percentile intervals summarize sensitivity to row sampling. No raw-data regeneration or animal-level independence is asserted. The transcript audit used structure-level in situ hybridization expression energy, with grid-level comparisons aligned to the common coordinate framework [10]. Macaque metadata and spatial exports were supplied from the Digital Brain portal [11].

## Finite benchmark and splits

Each system contains six binary variables, up to 42 possible unary and pairwise parity constraints, and a designated query variable. Constraints are represented by 42 multi-hot indicators and six query indicators. The exact labelling oracle evaluates all 64 assignments: no consistent assignments implies contradiction; multiple values of the query imply ambiguity; a unique value implies an answerable system. The oracle is used in generation and scoring only. Valid controls arise from a randomly sampled latent assignment; contradictory cases are sampled from arbitrary constraint sets and rejected if satisfiable. Ambiguous sets are selected from satisfiable candidates. Canonical constraint sets, not only prompt ids, are disjoint across splits. Choices are true and false, with independently randomized display order. The neural head classifies semantic truth; the inference harness maps the class to the displayed choice, avoiding impossible shuffled-index supervision.

## Differentiable predictive hierarchy

The compact model uses an input projection to 48 features, eight hidden states of width 48 and linear generative maps. Let $x_0$ denote the embedded observation; for $l=0,\ldots,L-1$ define $r_l=x_l-g_l(x_{l+1})$, and define the top residual $r_L=x_L-p$ for a learned prior $p$. The state relaxation is gradient descent on

$$F=\frac12\sum_{l=0}^{L-1}\pi_l\lVert r_l\rVert_2^2+\frac12\lVert x_L-p\rVert_2^2.$$

The input is held fixed during relaxation. With $g_l(x)=W_lx+b_l$, the update can be computed explicitly from adjacent residuals, without nested autodifferentiation. Six steps use learning rate 0.22. The raw RMS magnitude of the gradient, maximized over levels, is a convergence diagnostic with tolerance 0.001 after three updates. The readout concatenates the eight hidden states. Training uses cross-entropy plus 0.025 times the mean residual energy and top-prior penalty; the inference objective above is the unnormalised form whose local gradient is evaluated. All steps remain differentiable during training. Unit tests compare the analytical gradient to autograd and verify nonzero finite gradients on the trainable parameters.

## Zonal variational monitor and calibration

Layerwise mean squared residuals are averaged within equally sized engineering groups. The log-energy vectors are standardized using answerable training trajectories only. Each group has a GRU of width 16, a diagonal three-dimensional Gaussian latent head and a linear decoder. The hub is trained on ungoverned six-step clean trajectories to reconstruct each standardized zonal energy with a reconstruction loss plus 0.01 times the latent KL penalty. The deterministic inference score uses posterior means for reconstruction and the same penalized KL. Channel drive thresholds $\theta_z$ are fixed at the 80th percentile of scores on independent clean calibration sequences. For a fixed simulated interval $\Delta=0.1$ and $\tau=0.25$,

$$C_z(t+\Delta)=e^{-\Delta/\tau}C_z(t)+(1-e^{-\Delta/\tau})[D_z(t)-\theta_z]_+.$$

For local routing, layer precision is $\pi_l=\exp[-0.35\,\min(C_{z(l)},8)]$; pooled routing uses the maximum across zones for each layer; reversed routing assigns zones in reverse order; off routing uses unit precision. Scalar models use one group. A separate threshold is the 95th percentile of peak pooled brake scores on clean calibration trajectories for the same mode (minimum 0.0001), and crossing it triggers abstention. There is no stimulus- or label-dependent intervention, and no calibration using test examples. Parameters are reset per episode.

## Training, comparisons and statistical reporting

All runs used PyTorch 2.16.0+cpu, Python 3.12, two CPU threads, seeds 0–2, AdamW with learning rate 0.002 for 35 cortical/Transformer epochs (batch size 128), and the validation checkpoint minimizing cross-entropy. The recurrent hub used 16 epochs with learning rate 0.003. The compact Transformer chunks the 48 features into six tokens, embeds them to 48 dimensions and uses two four-head attention encoder layers with 96-dimensional feed-forward blocks. Confidence baselines use one minus the maximum softmax score, with a 95th percentile threshold on clean calibration cases. Each zone count trains a separate hub on the same cortex; routing alternatives share the same hub. The number of channels therefore changes parameter count. The noise test applies Gaussian perturbations to the input features; the structural shift uses disjoint 13–15-constraint systems and frozen parameters.

A response is erroneous if its substantive choice is wrong or if the system is unanswerable. Coverage is the fraction not abstained, and selective risk is the error fraction among answered cases. AURC averages cumulative risk over confidence-ordered fixed-horizon predictions; AUROC and AUPRC detect oracle-defined unanswerability from fixed-horizon diagnostic scores, not test-tuned thresholds. We report means and sample standard deviations across seeds; no significance tests are claimed. The class space and design differ from the archived V1 challenge, and its $H_E$ metric is not directly comparable with V2 accuracy.

# Data availability

The source mouse atlases are public [8–10], and the macaque data are accessible via the Digital Brain portal [7,11]. The companion package contains the supplied derived matrices, metadata and V1 run records, the V2 generated systems, individual predictions, analysis outputs and checkpoints. Raw Allen API responses were unavailable for this revision. A permanent repository/DOI accession, source-data redistribution terms and access details require author confirmation before submission.

# Code availability

The accompanying V2 release includes the Python benchmark generator, predictive hierarchy, recurrent monitor, ablations, structural shift and biology analysis scripts, software tests, output records and instructions. The earlier project is available at https://github.com/cristianmi24/Metaclaustrum-main. This is a separate working package; its version has not been pushed to that repository. Archive the exact final release with a DOI before submission.

# Author declarations

Affiliations, correspondence, author contributions, funding and competing interests require confirmation by the authors. This revision uses existing public atlas data and synthetic computational systems; no new animal or human experiments were conducted. Ethics and data-use statements should be confirmed against the source studies. OpenAI ChatGPT assisted in software implementation, analysis, manuscript drafting and figure generation; both authors must review and approve the work before submission.

# References

1. Geifman, Y. & El-Yaniv, R. Selective classification for deep neural networks. *Adv. Neural Inf. Process. Syst.* **30** (2017). https://arxiv.org/abs/1705.08500
2. Rao, R. P. N. & Ballard, D. H. Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nat. Neurosci.* **2**, 79–87 (1999). https://doi.org/10.1038/4580
3. Caro, M. F. et al. Endogenous metacognitive governance via cortico-claustrum predictive coding loops. Project manuscript, supplied PDF (2026; unpublished).
4. Jackson, J. et al. Inhibitory control of prefrontal cortex by the claustrum. *Neuron* **99**, 1029–1039.e4 (2018). https://doi.org/10.1016/j.neuron.2018.07.031
5. White, M. G. et al. Anterior cingulate cortex input to the claustrum is required for top-down action control. *Cell Rep.* **22**, 84–95 (2018). https://doi.org/10.1016/j.celrep.2017.12.023
6. Madden, M. B. et al. A role for the claustrum in cognitive control. *Trends Cogn. Sci.* **26**, 1133–1152 (2022). https://doi.org/10.1016/j.tics.2022.09.006
7. Lei, Y. et al. Single-cell spatial transcriptome atlas and whole-brain connectivity of the macaque claustrum. *Cell* **188**, 3863–3881.e25 (2025). https://doi.org/10.1016/j.cell.2025.02.037
8. Oh, S. W. et al. A mesoscale connectome of the mouse brain. *Nature* **508**, 207–214 (2014). https://doi.org/10.1038/nature13186
9. Lein, E. S. et al. Genome-wide atlas of gene expression in the adult mouse brain. *Nature* **445**, 168–176 (2007). https://doi.org/10.1038/nature05453
10. Wang, Q. et al. The Allen Mouse Brain Common Coordinate Framework: a 3D reference atlas. *Cell* **181**, 936–953.e20 (2020). https://doi.org/10.1016/j.cell.2020.04.007
11. Digital Brain. Macaque Claustrum Atlas data portal. https://macaque.digital-brain.cn/
"""
def bio(k):
    d=b[k];return f"{100*d['share']:.2f}% [{100*d['bootstrap_percentile'][0]:.2f}, {100*d['bootstrap_percentile'][1]:.2f}]"
replace={'BIO_RAW_U':bio('raw_uncentered'),'BIO_RAW_C':bio('raw_centered'),'BIO_LOG_U':bio('log1p_uncentered'),'BIO_LOG_C':bio('log1p_centered'),'TFACC':fmt('transformer_confidence','answerable_accuracy'),'ACC':fmt('local_4','answerable_accuracy'),'AUROC':fmt('local_4','auroc'),'AUPRC':fmt('local_4','auprc'),'AURC':fmt('local_4','aurc'),'TRUEABST':f"{100*val('local_4','abstain_unanswerable'):.1f}%",'FALSEABST':f"{100*val('local_4','false_abstention'):.1f}%",'COVER':fmt('local_4','coverage'),'RISK':fmt('local_4','selective_risk'),'OFFRISK':fmt('off_4','selective_risk'),'TABLE_ROWS':table(),'NOISE_AUROC':fmt('local_4_noise_0.8','auroc'),'NOISE_COV':fmt('local_4_noise_0.8','coverage'),'NOISE_FALSE':fmt('local_4_noise_0.8','false_abstention'),'SHIFT_AUROC':sf('auroc'),'SHIFT_FALSE':sf('false_abstention'),'STEPS':fmt('local_4','steps')}
# Only replace unique placeholder contexts; preserve metric labels elsewhere.
for k in ['BIO_RAW_U','BIO_RAW_C','BIO_LOG_U','BIO_LOG_C','TFACC','TRUEABST','FALSEABST','OFFRISK','TABLE_ROWS','NOISE_AUROC','NOISE_COV','NOISE_FALSE','SHIFT_AUROC','SHIFT_FALSE','STEPS']:body=body.replace(k,replace[k])
body=body.replace('achieved ACC and','achieved '+replace['ACC']+' and').replace('achieved AUROC, with AUPRC and AURC.','achieved AUROC '+replace['AUROC']+', AUPRC '+replace['AUPRC']+' and AURC '+replace['AURC']+'.').replace('Coverage was COVER; selective risk was RISK.','Coverage was '+replace['COVER']+'; selective risk was '+replace['RISK']+'.')
body=body.replace('LAT_LOCAL',lf('local_4')).replace('LAT_CORTEX',lf('cortex')).replace('LAT_TF',lf('transformer'))
md='---\ntitle: "Anatomical constraints and computational limits of claustrum-inspired metacognitive control"\nauthor:\n  - Manuel Caro\n  - Ana Otalvaro\nfontsize: 11pt\ngeometry: margin=0.85in\n---\n\n# Abstract\n\n'+abstract+'\n\n'+body.strip()+'\n'
(work/'Metaclaustrum_V2_NMI.md').write_text(md,encoding='utf8');print('Abstract words',len(abstract.split()))
