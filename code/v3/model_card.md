# Metaclaustrum V3 model card
Research prototype, authors Manuel Caro and Ana Otalvaro (affiliations and contact to confirm).
- Architecture: eight-layer predictive coding hierarchy, 48 input indicators, widths 128 and 256; six inferential steps; frozen learned weights, clean-only score reference and calibration.
- Task: classify the uniquely answerable Boolean query, or defer a query when the score exceeds the clean threshold. Not a semantic classifier of contradiction versus ambiguity.
- Data: synthetic Boolean constraints; 12,000 clean training, 1,000 validation, 1,000 clean original calibration, 2,000 mixed original test examples per seed. Fresh reference and calibration each 800 clean, fresh test 1,000 mixed; no canonical overlap with original partitions within a seed.
- Evaluation: five seeds per width; AUROC, AUPRC, conditional deferral and coverage, accuracy, selective risk; AUROC 0.755 at width 256 for local fusion; feedback-off 0.755. See source metrics and supplement.
- Intended use: experimental study of failure scoring in controlled synthetic inference. Not recommended for medical, legal, educational or other consequential decisions, not evidence of animal or human self-awareness.
- Caveats: weak contradiction detection, no matched-coverage superiority established, no independent external benchmark, no anatomical zone registration, no prospective confirmation. No claim of energy efficiency.
- Reproduction: see REPRODUCE.md, weights in inputs/full_7e37e1dd6af9_resultados.zip. For publicly distributed code and biological data, author licensing and attribution still to be approved.
