---
title: "Calibrating predictive-coding monitors for selective inference reveals limits of claustrum-inspired zonal control"
author:
  - Manuel Caro
  - Ana Otalvaro
fontsize: 11pt
geometry: margin=0.85in
---

# Abstract

Biologically inspired metacognition requires distinguishing answer competence, failure detection and the causal contribution of regulatory circuitry. We evaluated a claustrum-inspired predictive hierarchy on disjoint Boolean constraint systems, scaling from 40,802 to 1,069,570 cortical parameters. At the largest scale, answerable accuracy reached 89.0%, yet a recurrent four-channel monitor detected unanswerability below chance (AUROC 0.435). We redesigned monitoring using clean-reference ranks of predictive confidence and two-sided residual deviations. On fresh tests across five seeds, fusion with local feedback achieved AUROC 0.755 versus 0.733 for confidence alone, while detecting 29.3% versus 13.0% of unanswerable cases. Removing feedback achieved AUROC 0.755, indicating that the improvement primarily reflects scoring rather than zonal control. Separately, an audit of macaque retrograde tracing recovered 191,478 labelled-cell records; 189,896 matched injection metadata. The export lacks projection-zone assignments. These results identify calibration as a tractable improvement and anatomical mapping and causal regulation as unresolved requirements for biologically grounded metacognition.

# Introduction

An intelligent system should distinguish an uncertain prediction from a problem that lacks a unique valid answer. Selective classification formalizes this distinction operationally by allowing a predictor to defer [1]. However, an abstention mechanism need not understand its own limitations: low confidence, distributional anomalies and logical inconsistency can all cause deferral without constituting a shared internal state. Establishing metacognitive regulation therefore requires an explicit task definition and controls that separate the monitoring signal from the feedback pathway.

Predictive coding provides a computational framework in which mismatches between hierarchical predictions and states drive inference [2]. The claustrum offers a biological motivation for studying distributed regulation. Anatomical and physiological studies implicate claustral circuits in cortical interaction and cognitive control [3–5]. In macaques, a combined transcriptomic and tracing study reported distinct projection-selective zones and 48 transcriptome-defined cell types [6]. This anatomy motivates, but does not identify, a mapping from an artificial hierarchy to biological zones. A learned scalar or a fixed grouping of layers cannot establish such correspondence by itself.

The original Metaclaustrum hypothesis proposed that endogenous prediction-error dynamics could identify impasse and attenuate cortical precision. An implementation audit exposed problems with supervision, gradient flow and the relation between logical stopping and computational cost. Our corrected prototype used finite Boolean constraint systems with independently verifiable answerability. It subsequently acquired substantial object-level competence, permitting a more stringent test of the monitor.

Here we address three questions. First, does larger-scale learning rescue an initially weak recurrent monitor? Second, can a clean-only recalibration of internal residual signals improve discrimination beyond predictive confidence? Third, does localized feedback add measurable benefit beyond the same monitor without feedback? We also construct an empirical tracing summary to specify which biological constraints are available and which remain unresolved. The computational and anatomical analyses are explicitly separate; no anatomical routing assignment is invented.

# Results

## Scaling improves answer competence but not recurrent monitoring

The scaled experiment comprised two cortical widths (128 and 256), each evaluated across five seeds. Every run used 12,000 answerable training systems, 1,000 validation systems, 1,000 clean calibration systems and 2,000 test systems. Half the test systems had a unique answer; one quarter were ambiguous and one quarter inconsistent. The original monitor used recurrent generative heads over grouped layer prediction errors, calibrated without unanswerable examples. The pilot at width 48 used one seed, 2,400 training systems and 600 test systems; four-channel accuracy was 61.3% and detection AUROC 0.531. These pilot and scaled results differ in data volume as well as model width.

In the scaled experiment, width-256 cortical confidence achieved mean answerable accuracy of 89.0% and detection AUROC of 0.732. The corresponding four-channel recurrent monitor retained 88.9% accuracy but achieved AUROC of 0.435, deferring 6.1% of unanswerable examples and 5.3% of answerable examples. Its mean selective risk was 55.4% at 94.3% coverage; the confidence baseline obtained 52.3% at 90.4% coverage. Risk comparisons must account for their different operating points.

| Method | Width 128 accuracy | Width 128 AUROC | Width 256 accuracy | Width 256 AUROC |
|:--|--:|--:|--:|--:|
| Cortex confidence | 0.878 | 0.723 | 0.890 | 0.732 |
| Transformer confidence | 0.850 | 0.706 | 0.706 | 0.645 |
| Scalar monitor | 0.871 | 0.381 | 0.889 | 0.366 |
| Local, 2 channels | 0.871 | 0.370 | 0.888 | 0.397 |
| Local, 3 channels | 0.871 | 0.397 | 0.888 | 0.396 |
| Local, 4 channels | 0.874 | 0.472 | 0.889 | 0.435 |
| Local, 6 channels | 0.872 | 0.445 | 0.890 | 0.448 |
| Local, 8 channels | 0.874 | 0.464 | 0.889 | 0.470 |

**Table 1 | Scaled recurrent-monitor benchmark.** Mean over five runs per width. Accuracy is among answerable cases before accounting for deferral. AUROC discriminates unanswerable from answerable systems. The Transformer is an approximately parameter-matched comparison, not an optimized state-of-the-art solver.

At width 256, local and pooled four-channel routing differed in their response/deferral decision on only one of 10,000 test evaluations; local and reversed routing also differed on one. Across both widths, the differences were two and one, respectively. These comparisons use the same five seed datasets at each width, not ten independent data draws. Width-256 four-channel AUROC was 0.452 under a structural shift (13–15 constraints); Gaussian noise with standard deviation 0.4 produced AUROC 0.424, false deferral 49.3% and coverage 55.8%. The median measured GPU latency per batch of 128, averaged across runs, was 35.35 ms for local control and 1.87 ms for the Transformer. No energy saving was established. The cortex had learned a useful decision function, whereas the recurrent monitoring and routing hypothesis remained unsupported (Supplementary Table 1).

## Clean-reference fusion improves failure detection

To investigate whether internal residuals contain information that the recurrent score failed to expose, we replaced its learned reconstruction-error score with a non-parametric, two-sided deviation score. The trained cortical weights remained frozen. Each reference set contained 800 new answerable systems; another 800 answerable systems calibrated a deferral threshold. Each fresh test contained 1,000 systems (500 answerable, 250 ambiguous and 250 inconsistent), disjoint by constraint set from all four original partitions for the corresponding seed and from both new clean partitions. We used the same new partitions for all variants and both widths within a seed. This is an exploratory redesign following the negative earlier results, not a prospectively registered confirmation.

![**Fig. 1 | Clean-reference monitoring architecture.** Frozen hierarchical inference produces a confidence signal and layer residuals. Clean reference distributions convert both to ranks. An equal-weight score is calibrated on a distinct clean split, and optional feedback changes precision before the terminal decision. The feedback groups are computational channels, not mapped anatomical zones.](figures/architecture.png){width=95%}

At width 256, residual ranks alone achieved AUROC 0.618 (s.d. 0.032), and confidence alone 0.733 (s.d. 0.024). Fusion with local feedback increased AUROC to 0.755 (s.d. 0.024). The paired mean difference from confidence was 0.0222 (descriptive 95% Student t interval 0.0091–0.0352; five paired seeds). All five differences were positive (Supplementary Table 2). Deferral on unanswerable systems increased from 13.0% to 29.3%, while false deferral remained near the nominal 5% clean-calibration target (5.3% and 4.9%, respectively). Accuracy remained 89.1%. At width 128, the same contrast yielded a mean AUROC improvement of 0.0141 (descriptive interval 0.0050–0.0232). The absolute false-deferral rate and coverage depend on the test mixture and do not guarantee deployment performance.

![**Fig. 2 | Scaling and recalibration.** Points show seed means; horizontal bars indicate sample standard deviations across five seeds. Panel a uses the original scaled test. Panel b uses fresh disjoint tests of the redesigned monitor on frozen checkpoints. Dashed line: AUROC 0.5. Panels are distinct experiments; their numerical differences are not paired causal effects.](figures/monitor_results.png){width=100%}

| Fresh-test monitoring, width 256 | Accuracy | AUROC | Unanswerable deferral | False deferral | Coverage |
|:--|--:|--:|--:|--:|--:|
| Confidence | 0.894 | 0.733 | 13.0% | 5.3% | 90.9% |
| Residual | 0.894 | 0.618 | 15.8% | 4.8% | 89.7% |
| Fusion, feedback off | 0.894 | 0.755 | 28.0% | 4.4% | 83.8% |
| Fusion, local | 0.891 | 0.755 | 29.3% | 4.9% | 82.9% |
| Fusion, pooled | 0.892 | 0.749 | 25.7% | 4.8% | 84.7% |
| Fusion, reversed | 0.896 | 0.751 | 26.1% | 4.5% | 84.7% |

**Table 2 | Redesigned monitor.** Means across five seeds; all score variants have independently fitted clean thresholds. Deferral rates are conditional on the indicated answerability category.

The benefits differed by failure type. At width 256, local fusion achieved AUROC 0.895 for ambiguity versus unique answerability, compared with 0.831 for confidence alone. In contrast, AUROC for inconsistency versus unique answerability was 0.615, below the confidence baseline of 0.635. Thus the combined score does not provide reliable contradiction detection; its aggregate improvement primarily reflects the ambiguous stratum. These analyses distinguish error types using oracle labels for evaluation only; the monitor does not output a semantic diagnosis of contradiction versus ambiguity.

## Stronger feedback does not establish a local-control advantage

In contrast to the original very small brake signals, the redesigned local feedback reduced mean precision to 0.964, with 11.0% of example-step-layer precision values below 0.9 (width 256). Pooled control reduced it further to 0.898. The perturbation therefore changed the executed state dynamics. Nevertheless, the local and off variants had nearly identical AUROC: the paired mean difference was 0.00034 (descriptive interval −0.00289 to 0.00357). At width 128 the difference was 0.00006 (−0.00190 to 0.00202). Local fusion slightly exceeded reversal at width 256 but not at width 128, and the benefit did not survive the more direct off control. No superiority of a four-channel anatomical mechanism is claimed (Supplementary Table 3).

## Empirical macaque connectivity constrains biological interpretation

We examined the atlas associated with the macaque claustrum study [6,7]. The supplied tracing archive contained 18,789 members; 12,050 JSON files were parsed without parser failures. From 5,226 slice-cell files, 2,487 were non-empty and 191,478 records contained explicit injection and region identifiers, plus both coordinate pairs. Independent reaggregation reproduced every joint count. The tracing export contained 99 injection identifiers; exact matching to the 171-row injection metadata identified 97, accounting for 189,896 records (99.17%). Two unmatched identifiers accounted for 1,582 records. Fifty-one sample identifiers had at least one cell record; 58 had at least one slice-cell file. Twenty-two exact repeated records within a slice were retained in the primary analysis and removed in a sensitivity table.

![**Fig. 3 | Observed macaque connectivity and metadata coverage.** Panel a shows the observed proportions of left- and right-prefixed region labels for the 12 target-area labels with the highest raw counts, restricted to exact injection metadata matches; this is a descriptive display, not a hemispheric preference estimate. Panel b shows the number of records linked and not linked to injection metadata.](figures/atlas_results.png){width=100%}

We constructed a 99 × 13 injection-by-original-region-label count matrix and a matched 66 × 13 injection-target-area-label matrix. The 13 labels (Supplementary Table 4) include spelling variants and adjacent-region labels; they are not 13 independently established compartments. The signed region identifiers −139 and +139 accounted for 149,339 and 40,429 records, respectively; 1,710 carried identifier 0. These are counts of exported retrograde-labelled cell records, not necessarily unique neurons, synaptic strengths, or reciprocal cortical-to-claustral connectivity. Within-row fractions are descriptive; the total-extrinsic-cell field was missing in the injection metadata. Neither injection volume nor sampling differences were corrected, and absence of an export record is not an anatomical zero.

The companion transcriptomic export contained 48 cell-type annotations, 3,790 density-table rows and 87,209 marker-gene rows. Filtering the marker table for the hypothesized genes returned 39 TLE4, 38 OPRK1, 36 GRIA1 and 28 GNAO1 rows; CAR3 was absent from that filtered table. These rows describe gene–cell-type associations, not counts of cells or receptor density. In an earlier Allen mouse projection-density audit (185 × 838, archived filename incorrectly called human), the first three singular components captured 58.3% of uncentred squared magnitude and 49.6% after column centring. This result neither fixes a three-dimensional metacognitive latent space nor identifies four primate zones. Human, mouse and macaque results must not be conflated. The current macaque exports lack the published zone membership or spatial registration needed to estimate a zone-specific routing matrix.

# Discussion

Failure detection and answer competence were dissociable. Increasing the model width and training volume produced competent object-level inference while leaving the original recurrent monitor below chance. Two-sided calibration made internal residuals useful in combination with confidence on a new set of systems without adding unanswerable training examples. The result supports a practical scoring strategy but not a claim of biological self-awareness, endogenous semantic recognition of impasse, or learned specialized zones.

The decisive comparison is the same fusion monitor with feedback disabled. Because it reached essentially the same discrimination, the new result primarily identifies a monitoring rather than regulatory advantage. Even the stronger precision perturbation cannot establish an anatomically specific causal benefit. A score can improve selective decisions while the actuator is unnecessary. Similarly, failure-type discrimination indicates that the aggregate score benefits chiefly from ambiguity rather than contradiction; the latter requires dedicated modelling and independent tests. Lower selective risk at lower coverage is not evidence of dominance at equal coverage.

Anatomical evidence strengthens the motivation but also limits the model. The macaque study establishes spatially structured connections [6], whereas our downloaded subset provides injection associations and local region labels, not the published four-zone partition. Consequently we retain four computational channels solely as an experimental condition. A future anatomical implementation should register each traced cell to an official projection-zone mask, estimate a zone-by-target matrix with injection-level normalization, define the artificial module-to-target correspondence independently of performance, and compare that matrix with uniform and permuted matrices while holding architecture and training budget fixed. The present study does not perform that mapping.

Further evaluation requires prospective replication on a benchmark beyond Boolean constraint systems, new independent training seeds, a stronger optimized Transformer baseline, uncertainty intervals over additional seeds, and a fixed operating policy evaluated at matched coverage. The current synthetic task makes answerability precisely checkable but may permit shortcuts in constraint structure. The redesigned score was chosen after observing weaknesses in an earlier monitor, though its new test was not used for tuning. Its performance under distribution shift and noise, and computational cost under actual dynamic execution, remain untested in this revision. The original 760-million-parameter theoretical system is not reproduced. The contribution is a controlled negative result about zonal control together with an experimentally tested calibration redesign, not validation of the original strong governance claims.

# Methods

## Benchmark and original training

Each problem consists of Boolean unary assignments and pairwise exclusive-or constraints over six variables, plus one queried variable. The input is a 48-dimensional indicator vector (42 possible atoms and six query indicators). The exact oracle enumerates all 64 assignments: no satisfying assignment defines inconsistency, two feasible values define ambiguity, and one feasible value defines answerability. Canonical sets of constraints, rather than individual queries, determine split membership. Training contains only answerable systems. The oracle is used to generate and label the benchmark; its results are not input features. For the scaled experiment, the eight-layer cortical hierarchy was trained for 60 epochs with AdamW (learning rate 0.002; batch 256), cross-entropy plus 0.025 times its internal energy, gradient clipping at 5, and checkpoint selection by validation cross-entropy. A Transformer with approximately matched parameters was trained with cross-entropy. Recurrent heads were fitted for 24 epochs using reconstruction error plus 0.01 KL divergence. Calibration and test were separate. The original run used Tesla T4 GPUs with PyTorch 2.14.1+cu130 (recorded by the run). All run metrics and weights were preserved.

## Frozen cortical inference and rank recalibration

The eight-layer frozen cortex computes an input encoding and initial states through tanh-transformed linear maps. For layer $j$, the residual is $r_j=s_{j-1}-g_j(s_j)$, with the encoded input as $s_0$. Inferential updates take six steps of size 0.22 using the local gradient of weighted squared residuals and a top-layer quadratic prior. Energy $e_{kz}$ is the log of the mean squared residual over the two adjacent layers assigned to computational channel $z$ at step $k$. Precision scales the residual-gradient contributions, not the raw residual measurement.

For each step and channel we estimate the median $m_{kz}$ using the new clean reference set. The reference distribution of absolute deviations $|e_{kz}-m_{kz}|$ defines its empirical CDF $F_{kz}$. The two-sided rank is

$$q_{kz}=F_{kz}(|e_{kz}-m_{kz}|),\qquad A=\tfrac{1}{24}\sum_{k=1}^{6}\sum_{z=1}^{4}q_{kz}.$$

For numerical implementation we use an empirical upper rank with smoothed endpoints $(\operatorname{rank}+0.5)/(n+1)$. The confidence score $U$ is the empirical reference rank of $1-\max_y p(y\mid x)$, where probabilities are the softmax of terminal logits. The fixed fusion score is $S=(A+U)/2$. Both ranks increase with anomaly or uncertainty, without fitting on unanswerable examples. Deferral occurs when a score strictly exceeds its independently fitted 95th percentile (higher empirical quantile) on the new clean calibration set. No semantic failure category is predicted.

## Feedback intervention and controls

The optional feedback update is

$$c_{k+1,z}=0.5c_{kz}+0.5\,\mathrm{clip}((q_{kz}-0.9)/0.1,0,1),\qquad \pi_{k+1,j}=\exp(-c_{k+1,g(j)}).$$

Local routing assigns channels to adjacent layer pairs. Reversed routing reverses channel order while maintaining the same scores; pooled routing broadcasts the maximum channel signal; off routing sets precision to one. Feedback is bounded, and all modes execute six inferential steps. No runtime savings from deferral are claimed. The equal fusion weights, feedback constants and tails were design choices fixed before evaluating the new test, not optimized hyperparameters or biological receptor estimates.

## Fresh evaluation and statistical analysis

Frozen checkpoint tensors were loaded from the supplied PyTorch archive using an allow-listed NumPy reader. Original test predictions were reproduced with 100% agreement for every width–seed checkpoint against the original feedback-off predictions. New reference, calibration and test systems were generated with seeds 20261217–20261221, explicitly excluding all canonical constraint sets from the corresponding original four partitions and each preceding fresh partition. The same systems were used across comparisons. Two widths and five seeds produce 10,000 fresh test evaluations per method, but only five seed-level paired replicates per width.

AUROC and average precision discriminate unanswerable versus answerable systems, not correct versus incorrect predictions. Answerable accuracy is computed before abstention. Coverage is the accepted fraction. Selective risk is the fraction of accepted cases that are wrong or unanswerable. For type-specific AUROC we compare either ambiguous or inconsistent cases against answerable cases. Means and sample standard deviations are reported across seeds. Paired mean differences use descriptive 95% t intervals with four degrees of freedom; these small-sample exploratory intervals are not multiplicity-adjusted or confirmatory. The code and per-example results are provided for inspection (Supplementary Note: reproduction protocol).

## Biological data audit

The source macaque dataset is the Brain Science Data Center release [7]. Original file hashes, schema inventories and exact joint counts are retained in the derived audit. We parsed per-slice cell JSON and joined injection identifiers exactly, retaining missing matches rather than guessing. Raw region label spellings were not collapsed. Matrices use observed record counts; within-row fractions divide by row totals, and zeros indicate absent records within this export. Exact duplicate signatures within a slice were counted as a sensitivity analysis. The archived Allen mouse audit [8,9] computed squared singular-value fractions, with and without column centring. No molecular or anatomical parameter was estimated from the tracing data for the computational experiments.

# Data availability

The macaque dataset is available at https://doi.org/10.12412/BSDC.1714460320.30001 subject to the source's access and reuse conditions. Derived audit files and synthetic data are included in the accompanying private working release. The original Allen atlas data are available through https://portal.brain-map.org/. Raw macaque data should be obtained from the source under its applicable licence; the present manuscript does not authorize redistribution. Archive the final permitted research release before submission.

# Code availability

The working package contains the frozen-checkpoint NumPy evaluator, original benchmark and model source, per-seed metrics, predictions, audit scripts, figures and manuscript source. Reproducing the frozen-checkpoint evaluation requires the previously supplied complete scaled-run archive. The earlier repository is https://github.com/cristianmi24/Metaclaustrum-main; this revision has not been pushed to that repository. A public versioned archive and permanent identifier remain to be established.

# Author declarations

Affiliations, correspondence, author contributions, funding, competing interests, animal-data ethics and reuse permissions must be confirmed by the authors before submission. This work used existing atlas data and synthetic computational experiments; no new animal or human experimentation was performed. OpenAI ChatGPT assisted in software implementation, analysis, drafting and figures; the authors must review, validate and take responsibility for the final work.

# References

1. Geifman, Y. & El-Yaniv, R. Selective classification for deep neural networks. *Adv. Neural Inf. Process. Syst.* **30** (2017). https://arxiv.org/abs/1705.08500
2. Rao, R. P. N. & Ballard, D. H. Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nat. Neurosci.* **2**, 79–87 (1999). https://doi.org/10.1038/4580
3. Jackson, J. et al. Inhibitory control of prefrontal cortex by the claustrum. *Neuron* **99**, 1029–1039.e4 (2018). https://doi.org/10.1016/j.neuron.2018.07.031
4. White, M. G. et al. Anterior cingulate cortex input to the claustrum is required for top-down action control. *Cell Rep.* **22**, 84–95 (2018). https://doi.org/10.1016/j.celrep.2017.12.023
5. Madden, M. B. et al. A role for the claustrum in cognitive control. *Trends Cogn. Sci.* **26**, 1133–1152 (2022). https://doi.org/10.1016/j.tics.2022.09.006
6. Lei, Y. et al. Single-cell spatial transcriptome atlas and whole-brain connectivity of the macaque claustrum. *Cell* **188**, 3863–3881.e25 (2025). https://doi.org/10.1016/j.cell.2025.02.037
7. Shen, Z. Macaque Claustrum Connectome, Single-cell, and Spatial Transcriptomics Dataset. Brain Science Data Center, Chinese Academy of Sciences (2025). https://doi.org/10.12412/BSDC.1714460320.30001
8. Oh, S. W. et al. A mesoscale connectome of the mouse brain. *Nature* **508**, 207–214 (2014). https://doi.org/10.1038/nature13186
9. Lein, E. S. et al. Genome-wide atlas of gene expression in the adult mouse brain. *Nature* **445**, 168–176 (2007). https://doi.org/10.1038/nature05470
