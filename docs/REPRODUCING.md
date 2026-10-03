# Reproduction workflow

1. Install the package in a fresh Python environment.
2. Run `pytest`; this exercises the full offline pipeline on generated data.
3. Prepare datasets as described in `DATASETS.md`.
4. Fit the offline profile panel with `sps calibrate --config
   configs/paper.yaml --output artifacts/calibration/profiles.json`.
5. Resolve `configs/paper.yaml` for the available hardware and run
   `python scripts/run_all.py --config configs/paper.yaml`.
6. Generate figures and LaTeX tables with
   `python scripts/build_report.py --results artifacts/results --output artifacts`.

Raw records are retained separately from presentation. Each experiment writes a
manifest with its resolved configuration and environment. Do not compare smoke
numbers with the paper: smoke mode validates behavior only. For exact numerical
comparison, use the paper dataset splits, five declared seeds, full calibration
panel, matching victim checkpoints, and the same FPR cap.

The deterministic planner directly executes the published first-match strategy
rules. An optional LLM planner may explain or propose a strategy, but its output
must pass the same candidate, role, and budget validator before execution.

Smoke mode uses the fast spectral backend. Benchmark mode uses BPR-trained
PyTorch GMF, graph propagation for LightGCN, and perturbed-view contrastive
training for XSimGCL. This separation keeps CI fast without silently replacing
the benchmark models.
