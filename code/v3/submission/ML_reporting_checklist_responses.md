# Machine learning reporting checklist — author working responses
For transfer to the current official Nature Portfolio ML Checklist v1.1 (https://www.nature.com/documents/ML-reporting-summary.pdf). This is not an official signed form.
- Corresponding author and last author review date: TO CONFIRM.
- Code/test/README: present in private archive; access to editors/reviewers can be provided; public deposition and DOI pending. No CodeOcean capsule or standalone executable. Frozen original checkpoints included.
- Data sources: listed in Methods/Data availability; synthetic splits in archived data/predictions; not yet publicly deposited. Bias/limitations addressed in Discussion; exact canonical disjointness; external dataset availability conditioned on licence.
- Cleaning: extraction, exact ID matching, retention and duplicate sensitivity scripted; anatomical sources separate from computational benchmark.
- Architecture: predictive coding, four computational channels, not inferred anatomical zones; model card included.
- Splits: disjoint by canonical constraints within seed; original train/validation/calibration/test and fresh reference/calibration/test separately recorded; simulations do not establish real-world fidelity.
- Interpretability: signal diagnostics and interventions provided, not full interpretability validated.
- Metrics: defined in Methods; paired five-seed replication, no k-fold cross-validation.
- Benchmarks: bespoke Boolean systems; no community benchmark or state-of-the-art comparison. Simple majority-chance and confidence baselines, parameter-matched Transformer; ablations off/pooled/reverse.
- Independent fresh split from same generator: yes; independently sourced external dataset: no.
- Computing resources: original T4 hardware, training configuration and latency reported. New CPU rerun logged; no full carbon-footprint analysis or actual energy measurement.
