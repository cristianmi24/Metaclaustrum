# Metaclaustrum V5 — reproducibility release
Manuel Caro and Ana Otalvaro. Private author working package for Nature Machine Intelligence (Article). Final planned iteration, including negative results.

## Contents
- manuscript/ — canonical Markdown, editable DOCX, compiled PDF, LaTeX source, vector PDF/SVG and 600 dpi PNG figures, supplementary PDF.
- notebooks/ — V5 notebooks and exact experiment ZIP for upload to Drive, historical GPU notebooks and macaque extractors.
- code/v1–v5/ — versioned source, historic data, results and original protocol. Older versions are archived, not the final architecture.
- results/ — original returned V5 predictions, calibration, metrics, histories, completion flags, configs and contrasts. All seeds kept.
- results_historical/ — original V1 archive/manuscript and V4 GPU result ZIP. V2 and V3 historical results are in code/v2 and code/v3.
- audit/ — verification, figure, supplement and manuscript generation scripts and verification records.
- source_data/ — per-seed and per-panel sources for figures and supplements.
- SHA256SUMS.txt — file hashes, verify in extracted root with sha256sum -c SHA256SUMS.txt.

## Reproduce V5
Upload notebooks/Metaclaustrum_V5_Experimentos.zip to Google Drive. Open V5_01 and V5_02 notebooks with GPU enabled, run all cells in order. They resume completed arms from Drive. Do not change the design after inspecting test results. Configs record Python 3.13.18, PyTorch 2.14.1+cu130 and Tesla T4. For external text use transformers==4.57.3 and sentencepiece==0.2.1 (slow tokenizer), compatible CUDA/Torch, numpy, pandas, scipy, scikit-learn. For figures and documents add matplotlib, reportlab, python-docx, openpyxl, pandoc and TeX Live or Tectonic. Historical environments are in code/v2/requirements.txt and code/v3/requirements-reproduction.txt. Not every package version was logged; exact retraining equivalence on other hardware is not guaranteed.

Run from the package root:
    python audit/audit_results.py code/v5
    python audit/plot_figures.py
    python audit/build_supplement.py
    python audit/build_manuscript.py
    cd manuscript
    tectonic Metaclaustrum_V5_NMI.tex
The audit recalculates all 630 V5 routing/baseline rows and three DeBERTa AUROC/AUPRC/thresholds. Native DeBERTa accuracy is from reported metrics; full class scores not exported. Final checkpoints and frozen features were omitted from returned archives by design; retrieve from original Drive or regenerate via notebooks. Not an independent GPU retraining.

From code/v5 (alternative CLI):
    python synthetic.py --out regenerated_synthetic
    python train.py --task synthetic --data data/synthetic --matrix data/atlas/exploratory_doubly_stochastic_routing.csv --out rerun_synthetic --seeds 0 1 2 3 4 --epochs 25 --batch 256 --width 96
    python synthetic_baselines.py --data data/synthetic --out rerun_baselines
    python analyze.py --results rerun_synthetic
    python extract_features.py --data data/proofwriter --out rerun_features --batch 32 --max-length 384
    python train.py --task external --data data/proofwriter --features rerun_features --matrix data/atlas/exploratory_doubly_stochastic_routing.csv --out rerun_external --seeds 0 1 2 3 4 --epochs 25 --batch 256 --width 96
    python analyze.py --results rerun_external
    python train_transformer.py --data data/proofwriter --out rerun_deberta/seed0 --seeds 0 --epochs 3 --batch 16 --max-length 384 --three-class
Repeat the last command separately for seeds 1 and 2. Original protocol is in results/PROTOCOL.md. Do not discard the underperforming DeBERTa seed.

## Historical reproduction
V1: original code in code/v1/scripts and original ZIP; initial training/metric defects documented in the manuscript invalidate strong mechanistic interpretations.
V2: follow code/v2/README.md, use tests/test_v2.py for unit checks; legacy inputs and historical results included.
V3: follow code/v3/REPRODUCE.md. Original full-run archive with checkpoints in inputs/full_7e37e1dd6af9_resultados.zip; frozen NumPy replay, recalibration, biological matrices and verification included.
V4: follow code/v4/README.md; copy ../v3/inputs/full_7e37e1dd6af9_resultados.zip into inputs/ (not duplicated), then execute CPU scripts or package code/v4 contents for old notebook. The complete raw 205 MB ProofWriter archive is not included; external/proofwriter_data.py retrieves the official source, selected data already included. V4 GPU outputs in results_historical; historical README pending statuses superseded by final paper. For old transformer, install pinned versions above and use train_transformer_colab_compat.py (slow tokenizer); original retained.
Macaque: large original all-cells ZIP not duplicated (author Drive/source provider); extraction notebook and reduced cellular archive with metadata in code/v3/inputs reproduce matrices. Published S4–S7 spreadsheets and reconstruction code in code/v4/atlas. IoU is not directed synaptic strength and provisional clusters are not official registered masks.
Original repository: https://github.com/cristianmi24/Metaclaustrum-main. No push or DOI deposit performed.

## Submission checklist
Article guidelines: https://www.nature.com/natmachintell/content (3500 main words, 150-word abstract, 6 display items), https://www.nature.com/natmachintell/submission-guidelines/initial-formatting and https://www.nature.com/natmachintell/submission-guidelines/aip-and-formatting. Figure design: https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/. Abstract 132 words; ~2657 main words excluding legends; five figures, original editable 179-mm vector artwork and 600 dpi rasters. Additional figures/tables in Supplementary Information and source_data. Initial submission may be PDF, Word or LaTeX with compiled PDF.
Before journal submission confirm legal names, affiliations, corresponding author/email, contributions, funding, conflicts, data-use/ethics and licensing; archive permitted data/code/checkpoints permanently and insert DOI/links. The original large biological file and final checkpoints are not available in this archive. Official registered PSZ masks were not obtained. No public submission or acceptance is claimed.

## Script inventory (including archived notebooks)

- audit/audit_results.py: Verify V5 predictions, calibration, metrics and input/core code hashes.
- audit/build_manuscript.py: Build manuscript formats from canonical source.
- audit/build_supplement.py: Create supplement tables/PDF and figure source data.
- audit/format_docx.py: Style editable Word manuscript.
- audit/plot_figures.py: Publication figure generation.
- code/v1/scripts/descarga_macaque/agg_conn.py: Aggregate historical connectivity.
- code/v1/scripts/descarga_macaque/clean_matches.py: Clean legacy metadata matches.
- code/v1/scripts/descarga_macaque/dl_cells.py: Download historical macaque cell resources.
- code/v1/scripts/descarga_macaque/dl_conn_json.py: Download historical connectivity JSON.
- code/v1/scripts/descarga_macaque/dl_slices.py: Download historical macaque slices.
- code/v1/scripts/descarga_macaque/explore_assets.py: Inspect legacy atlas assets.
- code/v1/scripts/descarga_macaque/explore_macaque.py: Explore macaque data schema.
- code/v1/scripts/descarga_macaque/explore_viewer.py: Inspect legacy viewer.
- code/v1/scripts/descarga_macaque/get_viewer_bundles.py: Retrieve viewer bundles.
- code/v1/scripts/descarga_macaque/make_csvs.py: Write historical CSV tables.
- code/v1/scripts/descarga_macaque/probe_conn_api.py: Probe legacy connectivity endpoints.
- code/v1/scripts/descarga_macaque/probe_data.py: Probe legacy data schema.
- code/v1/scripts/experimentos_pytorch/common.py: Shared legacy training helpers.
- code/v1/scripts/experimentos_pytorch/cpcc/__init__.py: Package initialization.
- code/v1/scripts/experimentos_pytorch/cpcc/agent.py: Legacy inference agent wiring.
- code/v1/scripts/experimentos_pytorch/cpcc/baselines.py: Legacy comparator definitions.
- code/v1/scripts/experimentos_pytorch/cpcc/claustral_hub.py: Legacy claustral regulation module.
- code/v1/scripts/experimentos_pytorch/cpcc/config.py: Legacy model configuration.
- code/v1/scripts/experimentos_pytorch/cpcc/cortical_lattice.py: Object-Level Cortical Lattice: hierarchical predictive-coding network.
- code/v1/scripts/experimentos_pytorch/cpcc/epistemic_brake.py: Legacy braking implementation.
- code/v1/scripts/experimentos_pytorch/cpcc/l6_sensors.py: Legacy layer-six sensors.
- code/v1/scripts/experimentos_pytorch/cpcc/metrics.py: Version-specific scoring functions.
- code/v1/scripts/experimentos_pytorch/cpcc/spsc_generator.py: Legacy problem generator.
- code/v1/scripts/experimentos_pytorch/run_experiment1.py: Original V1 experiment 1 runner.
- code/v1/scripts/experimentos_pytorch/run_experiment2.py: Original V1 experiment 2 runner.
- code/v1/scripts/experimentos_pytorch/run_experiment3.py: Original V1 experiment 3 runner.
- code/v1/scripts/verificacion_biologica/verify_allen_data.py: Legacy Allen extraction/verification.
- code/v1/scripts/verificacion_zonal_ts/trace_impasse.ts: Legacy TypeScript impasse trace.
- code/v1/scripts/verificacion_zonal_ts/zonal_check.ts: Legacy TypeScript zonal demonstration.
- code/v2/audit_biology.py: Analyze archived biological datasets and matrix sensitivity.
- code/v2/benchmark_latency.py: Historical inference latency measurement.
- code/v2/dataset.py: Generate finite Boolean datasets and exact truth.
- code/v2/legacy/descarga_macaque/agg_conn.py: Aggregate historical connectivity.
- code/v2/legacy/descarga_macaque/clean_matches.py: Clean legacy metadata matches.
- code/v2/legacy/descarga_macaque/dl_cells.py: Download historical macaque cell resources.
- code/v2/legacy/descarga_macaque/dl_conn_json.py: Download historical connectivity JSON.
- code/v2/legacy/descarga_macaque/dl_slices.py: Download historical macaque slices.
- code/v2/legacy/descarga_macaque/explore_assets.py: Inspect legacy atlas assets.
- code/v2/legacy/descarga_macaque/explore_macaque.py: Explore macaque data schema.
- code/v2/legacy/descarga_macaque/explore_viewer.py: Inspect legacy viewer.
- code/v2/legacy/descarga_macaque/get_viewer_bundles.py: Retrieve viewer bundles.
- code/v2/legacy/descarga_macaque/make_csvs.py: Write historical CSV tables.
- code/v2/legacy/descarga_macaque/probe_conn_api.py: Probe legacy connectivity endpoints.
- code/v2/legacy/descarga_macaque/probe_data.py: Probe legacy data schema.
- code/v2/legacy/experimentos_pytorch_v1/common.py: Shared legacy training helpers.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/__init__.py: Package initialization.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/agent.py: Legacy inference agent wiring.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/baselines.py: Legacy comparator definitions.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/claustral_hub.py: Legacy claustral regulation module.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/config.py: Legacy model configuration.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/cortical_lattice.py: Object-Level Cortical Lattice: hierarchical predictive-coding network.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/epistemic_brake.py: Legacy braking implementation.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/l6_sensors.py: Legacy layer-six sensors.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/metrics.py: Version-specific scoring functions.
- code/v2/legacy/experimentos_pytorch_v1/cpcc/spsc_generator.py: Legacy problem generator.
- code/v2/legacy/experimentos_pytorch_v1/run_experiment1.py: Original V1 experiment 1 runner.
- code/v2/legacy/experimentos_pytorch_v1/run_experiment2.py: Original V1 experiment 2 runner.
- code/v2/legacy/experimentos_pytorch_v1/run_experiment3.py: Original V1 experiment 3 runner.
- code/v2/legacy/verificacion_biologica/verify_allen_data.py: Legacy Allen extraction/verification.
- code/v2/manuscript/build_manuscript.py: Build manuscript formats from canonical source.
- code/v2/manuscript/style_docx.py: Style historical Word manuscript.
- code/v2/metrics.py: Version-specific scoring functions.
- code/v2/model.py: Version-specific neural architecture; V5 graph encoder and gated routing.
- code/v2/run_experiments.py: Historical predictive-coding training and evaluation.
- code/v2/run_shift.py: Historical structural/noise robustness.
- code/v2/tests/test_v2.py: Historical unit tests for data, gradients and brake.
- code/v3/Metaclaustrum_V3_Reproduccion_Colab.ipynb: Colab workflow: Metaclaustrum V3 Reproduccion Colab.
- code/v3/biological/macaque/Metaclaustrum_Extraccion_Celular_Final.ipynb: Colab workflow: Metaclaustrum Extraccion Celular Final.
- code/v3/biological/macaque/build_matrix.py: Aggregate macaque tracing cell records by injection and raw labels.
- code/v3/biological/mouse/audit_biology.py: Analyze archived biological datasets and matrix sensitivity.
- code/v3/checks/verify.py: Version-specific reproducibility check.
- code/v3/computational/Metaclaustrum_GPU_Colab.ipynb: Colab workflow: Metaclaustrum GPU Colab.
- code/v3/computational/dataset.py: Generate finite Boolean datasets and exact truth.
- code/v3/computational/metrics.py: Version-specific scoring functions.
- code/v3/computational/model.py: Version-specific neural architecture; V5 graph encoder and gated routing.
- code/v3/computational/recalibrate.py: Frozen checkpoint evaluation and clean rank calibration.
- code/v3/computational/run_experiments.py: Historical predictive-coding training and evaluation.
- code/v3/computational/run_shift.py: Historical structural/noise robustness.
- code/v3/manuscript/format_docx.py: Style editable Word manuscript.
- code/v3/source_data/build_source_data.py: Historical tabular figure source generation.
- code/v3/source_data/plot_figures.py: Publication figure generation.
- code/v3/submission/build_supplement.py: Create supplement tables/PDF and figure source data.
- code/v4/Metaclaustrum_V4_Colab.ipynb: Colab workflow: Metaclaustrum V4 Colab.
- code/v4/atlas/reconstruct.py: Extract Table S6 and build provisional atlas mixing prior.
- code/v4/causal/atlas_replay.py: Compare atlas overlap prior with control matrices.
- code/v4/causal/causal_replay.py: Dose-matched feedback intervention and analysis.
- code/v4/causal/dataset.py: Generate finite Boolean datasets and exact truth.
- code/v4/causal/model.py: Version-specific neural architecture; V5 graph encoder and gated routing.
- code/v4/causal/recalibrate.py: Frozen checkpoint evaluation and clean rank calibration.
- code/v4/causal/train_controller.py: Fit supervised controller on frozen original cortex.
- code/v4/external/baseline.py: Fit text TF-IDF binary and three-class logistic baselines.
- code/v4/external/proofwriter_data.py: Parse and split official ProofWriter theories.
- code/v4/external/train_cortex.py: Train historical external predictive hierarchy.
- code/v4/external/train_transformer.py: Fine-tune DeBERTa and save scores.
- code/v4/external/train_transformer_colab_compat.py: Historical V4 slow-tokenizer compatibility script.
- code/v4/plot_results.py: Historical results plots.
- code/v4/verify.py: Version-specific reproducibility check.
- code/v5/analyze.py: Seed aggregation, paired intervals, group bootstrap and paired counterfactual statistics.
- code/v5/baseline.py: Fit text TF-IDF binary and three-class logistic baselines.
- code/v5/build_notebooks.py: Generate V5 Colab notebooks.
- code/v5/evaluate.py: Compute classification and selective risk metrics.
- code/v5/extract_features.py: Frozen DeBERTa pooled representation extraction.
- code/v5/model.py: Version-specific neural architecture; V5 graph encoder and gated routing.
- code/v5/synthetic.py: Generate balanced constraints, oracle labels, splits and counterfactuals.
- code/v5/synthetic_baselines.py: Fit logistic regression and ExtraTrees comparators.
- code/v5/train.py: Train V5 routing arms, checkpoint selection, calibration and inference ablations.
- code/v5/train_transformer.py: Fine-tune DeBERTa and save scores.
- notebooks/Metaclaustrum_Extraccion_Celular_Final.ipynb: Colab workflow: Metaclaustrum Extraccion Celular Final.
- notebooks/Metaclaustrum_Extractor_Macaco.ipynb: Colab workflow: Metaclaustrum Extractor Macaco.
- notebooks/Metaclaustrum_Extractor_Macaco_Subida_Directa.ipynb: Colab workflow: Metaclaustrum Extractor Macaco Subida Directa.
- notebooks/Metaclaustrum_GPU_Colab.ipynb: Colab workflow: Metaclaustrum GPU Colab.
- notebooks/Metaclaustrum_V3_Reproduccion_Colab.ipynb: Colab workflow: Metaclaustrum V3 Reproduccion Colab.
- notebooks/Metaclaustrum_V4_Colab.ipynb: Colab workflow: Metaclaustrum V4 Colab.
- notebooks/Metaclaustrum_V5_01_Sintetico.ipynb: Colab workflow: Metaclaustrum V5 01 Sintetico.
- notebooks/Metaclaustrum_V5_02_ProofWriter.ipynb: Colab workflow: Metaclaustrum V5 02 ProofWriter.
- notebooks/build_atlas_extractor.py: Generate atlas extraction notebook.
- notebooks/build_notebook.py: Generate historical Colab notebook.
