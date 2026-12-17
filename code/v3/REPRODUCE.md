# Metaclaustrum V3: reproducibility package
Private author working archive. Contains original GPU outputs and trained checkpoints, synthetic partitions, current code, predictions and derived anatomical matrices. Do not publish the inputs or derived biological files until source licensing and attribution are confirmed.

## CPU reproduction
Tested with Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.17.0. Install:
```
pip install -r requirements-reproduction.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python computational/recalibrate.py --archive inputs/full_7e37e1dd6af9_resultados.zip --out checks/recomputed
python biological/macaque/build_matrix.py --cells inputs/Macaco_celulas_conectividad.zip --injections inputs/injection_sites_info.csv --out checks/macaque_recomputed
python checks/verify.py
python source_data/build_source_data.py
```
The rerun compares all 60 numerical rows exactly and ten prediction JSONs byte for byte in the tested environment. Nine macaque CSV files are byte identical. Small platform-dependent floating point differences on other hardware can require tolerance-aware numerical comparison; do not silently relax checks. All original checkpoints reconstruct original feedback-off class predictions with exact agreement. The source-data generator regenerates numeric values, not a pixel-identical figure layout.

## GPU training
The archived training run is original_full_results/configuration.json, the original complete archive contains checkpoints, data and per-example outputs. computational/Metaclaustrum_GPU_Colab.ipynb records the GPU workflow. A full retraining was NOT repeated for this package; exact stochastic equivalence of future training is not guaranteed. Review the notebook's runtime setup and use the archived configuration (Tesla T4, PyTorch 2.14.1+cu130 as logged). The pilot archive is included separately.

## Biological data
Source: https://doi.org/10.12412/BSDC.1714460320.30001. The supplied cellular reduced archive and injection metadata reproduce the count matrices. The enormous original all-cells file remains in the author's Drive; its recorded SHA-256 is in biological/macaque/results/audit.json. Retrieve the authoritative original from the data provider and run the extraction notebook if redoing extraction from scratch. Original coordinate registration and four official zone assignments are not available here. Gene marker and density inputs are included privately. Mouse audit: see biological/mouse/audit_biology.py. The raw Allen matrix is included as supplied. Neither atlas is used to fit the model.

## Submission files
submission/ contains manuscript cross-referenced to the supplementary information, a supplement, draft cover letter and reporting checklist responses. model_card.md documents intended use and limitations. source_data/ contains per-panel CSVs plus the generating script. Confirm authors' identities, affiliations, correspondence, funding, interests, contributions, data-use terms, and a deposited permanent repository DOI before submission. No public deposit or submission action has been performed.

For recreated figures: install matplotlib==3.10.8 and run python source_data/plot_figures.py. The numerical inputs are exact; the re-rendered diagrams are not pixel-identical.
