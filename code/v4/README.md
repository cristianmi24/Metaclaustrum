# Metaclaustrum V4 — experiments to close scientific gaps
Private research package for Manuel Caro and Ana Otalvaro. These are **new measurements** and prospective GPU experiments, not a final NMI manuscript. The fixed V3 results stay intact.

## 1. Completed: frozen-cortex interventions
Two widths, five seeds, fresh reference/calibration/test sets. Each seed's canonical constraint sets are explicitly excluded from original/V3 partitions (and prior V4 experiment for the atlas experiment). Primary test 1,200 cases per seed, balanced 600 answerable, 300 ambiguous, 300 contradictory. Compare the actual local trajectory with replayed off, uniform, rotated and yoked interventions. For equal-dose controls, each example-step mean precision is conserved; all methods take six steps. Test labels are not used to fit clean thresholds; fixed coverage 85% uses rank selection on test scores only, not a deployment threshold. Paired seed t intervals descriptive.

At width 256:
* Local AUROC .759009 vs off .759690, uniform .759175; local-off mean delta -.000681, 95% descriptive interval [-.005464,.004103].
* Risk at 85% coverage: local .485294, off .484902, uniform .483922. No consistent causal advantage.
* In an additional disjoint test, exploratory atlas overlap routing .758559 vs off .756646 and uniform .757706; atlas-off delta .001912, interval [-.000949,.004774]; atlas-rotated mean delta .000189, interval [-.001190,.001568]. No statistically convincing spatial specificity. Atlas risk .487647 vs off .490196. Do not claim positive result just because mean increased.

## 2. Completed partially: official PSZ molecular data and published overlap
Lei et al., Cell (2025), DOI 10.1016/j.cell.2025.02.037. Official S4-S7 workbooks downloaded directly from the journal CDN. S6 contains 156x156 pairwise DZ IoU and official PSZ1–4 rows x 22 glutamatergic types. Exact values preserved, not renormalized. Mean cluster overlap is **not anatomical directed connectivity or synaptic weight**. Reconstructed clustering (Seaborn default average linkage on Euclidean similarity profiles; method inference, authors did not specify exact linkage) yields 49,39,13,55 injections in anchor-labelled PSZ1-like to PSZ4-like clusters, respectively. Anchors are examples stated by paper; not official per-injection membership. Alternative linkage ARI 0.884–0.954. Spatial masks in common atlas space are still missing. The exploratory routing prior is a doubly stochastic transform of reconstructed mean IoU, with heuristic ordering PSZ2,4,1,3; not biologically validated layer alignment. We test rotated controls and retain null findings.

## 3. Completed partially: external independent benchmark
ProofWriter (Tafjord et al., ACL Findings 2021; https://aclanthology.org/2021.findings-acl.317/). Official release V2020.12.3 OWA depth-5: 1,600 deterministically selected train theories (33,520 questions), all official dev theories divided by canonical hash into validation, reference, calibration, and all 948 official test theories (20,030 questions). Zero shared normalized canonical theory text between selected splits; 8,654 unknown and 11,376 known test items. ProofWriter is independently authored, but synthetically generated, not a real-world dataset. Unknown means not entailed or refuted, not inconsistent. No proof annotations are used in training features; depth metadata is evaluation only.
Actual CPU results: clean binary TF-IDF LR answerable accuracy .951125, unknown AUROC .512232; three-class supervised LR .593434 AUROC, native three-class acc .552821 (different unknown-label budget). Two-class accuracy is not overall OWA three-class accuracy.

## 4. GPU experiments pending — run notebook
Use the separate Colab notebook, upload this ZIP or place it in your Google Drive. It includes original weights, all new CPU results, the selected external splits, official supplements and scripts. CPU data reconstruction tested, Python GPU scripts syntax-checked but not run (PyTorch/CUDA unavailable here).
1. Prospective supervised controller: train shared parameterization under six routing arms, same labelled training sets; original cortex frozen. Also change routing after local/atlas training to test within-weight intervention. This changes the original clean-only assumption, report separately. No performance guarantee.
2. External cortex: fit TF-IDF and SVD only on clean train data, train fresh eight-layer cortex on ProofWriter true/false only, evaluate confidence, local/off/uniform and atlas permutations, fresh clean calibration. This is an architectural transfer with new training, not zero-shot use of old weights.
3. Stronger pretrained comparator: fine-tune DeBERTa-v3-small on same clean binary examples, select checkpoint using same validation groups. Optional fully supervised 3-class arm uses unknown labels and is separate. Not claimed SOTA; published SOTA numbers from differing protocols are not directly comparable. At least three seeds; preferably five.

GPU result folder must include metrics, predictions and training logs; archive original checkpoints where available. No result for GPU experiments yet. Do not select the best test seed or change the test after seeing results.

## CPU commands (from package root)
```bash
python atlas/reconstruct.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python causal/causal_replay.py --archive inputs/full_7e37e1dd6af9_resultados.zip --v3-results inputs/v3_results --out rerun_causal
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python causal/atlas_replay.py --prior-causal causal/results --matrix atlas/results/exploratory_doubly_stochastic_routing.csv --archive inputs/full_7e37e1dd6af9_resultados.zip --v3-results inputs/v3_results --out rerun_atlas
python external/baseline.py --data external/data --out rerun_baseline
python plot_results.py
```
Original 205 MB ProofWriter archive not duplicated: retrieve from the documented official URL and regenerate splits with external/proofwriter_data.py. SHA256 and audit in external/data/audit.json; derived dataset used for all comparisons is included. Respect dataset licensing and attribution before redistribution. All external data is private working material. Confirm author-provided official registration masks before making spatial claims.
