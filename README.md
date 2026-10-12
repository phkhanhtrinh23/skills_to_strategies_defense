# SPS: Skills–Profiles–Strategies Defense

Reference implementation of **SPS**, an adaptive defense against shilling attacks
on recommender systems. SPS selects complementary detector *skills* under a
per-round compute budget, keeps regime-conditional reliability *profiles* for each
skill, and switches dispatch *strategies* as the observable attack phase changes.
Skill reliability decays or refreshes as the attacker adapts.

The repository also contains an adaptive multi-phase attacker. It exists only to
evaluate the defense and is not a contribution of this package.

| Section | What it covers |
|---|---|
| [1. Install](#1-install) | Environment and optional extras |
| [2. Quick start](#2-quick-start) | Offline smoke run on generated data |
| [3. Datasets](#3-datasets) | ML-100K, ML-1M and Douban: download, preparation, format |
| [4. Reproducing the paper](#4-reproducing-the-paper) | Calibration, benchmark grid, report |
| [5. Experiments and outputs](#5-experiments-and-outputs) | Experiment names and the figures/tables they produce |
| [6. Scope](#6-scope) | What is implemented, and what is a stand-in |

## 1. Install

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

| Extra | Needed for |
|---|---|
| `.[torch]` | PyTorch victim models (GMF, LightGCN, XSimGCL) used in benchmark mode |
| `.[llm]` | The LLM planner (`defense.planner: llm`), which calls an OpenAI-compatible endpoint |
| `.[dev]` | Tests and linting |

The LLM planner reads `OPENAI_API_KEY`. The deterministic planner, which the smoke
configuration uses, needs no network access or credentials.

## 2. Quick start

The smoke configuration generates its own data, so it runs offline in a few
seconds:

```bash
pytest
sps validate-config --config configs/smoke.yaml
sps preflight --config configs/smoke.yaml
sps run --config configs/smoke.yaml --experiment detection-performance
sps report --results artifacts/results --output artifacts
```

Smoke mode checks that the pipeline is wired correctly and that every paper
figure and table can be produced. It does **not** reproduce the published numbers.
Records that cannot exercise a real external dependency in smoke mode are marked
`deterministic_smoke_control`.

To run SPS against the separately distributed attack package, make that package
importable and run:

```bash
pytest tests/test_agas_attack_integration.py -v
```

The test drives the attack's real coordinator, workers, action sanitization,
memory, recommender environment and episode runner, with an offline
deterministic completion stub in place of the LLM. It is skipped when the attack
package is not installed.

## 3. Datasets

The paper evaluates on three public rating datasets. Ratings are treated as
implicit feedback: every observed rating, whatever its value, becomes a positive
interaction. No rating threshold or k-core filter is applied.

| Short name | Source | Users | Items | Interactions | Density | Timestamps | Download | Prepared file |
|---|---|---:|---:|---:|---:|:---:|---|---|
| ML-100K | MovieLens 100K | 943 | 1,682 | 100,000 | 6.30% | yes | [GroupLens](https://files.grouplens.org/datasets/movielens/ml-100k.zip) | `data/raw/ml-100k/interactions.tsv` |
| ML-1M | MovieLens 1M | 6,040 | 3,706 | 1,000,209 | 4.47% | yes | [GroupLens](https://files.grouplens.org/datasets/movielens/ml-1m.zip) | `data/raw/ml-1m/interactions.tsv` |
| Douban | Douban Movie (HIN release) | 13,367 | 12,677 | 1,068,278 | 0.63% | no | [BUPT HIN datasets](http://shichuan.org/HIN_dataset.html) ([zip](http://shichuan.org/dataset/Semantic_Path.zip)) | `data/raw/douban/interactions.tsv` |

The Douban release is the one distributed with Shi et al., *Semantic Path based
Personalized Recommendation on Weighted Heterogeneous Information Networks*,
CIKM 2015. The archive contains `douban.mat`, whose user–movie relation holds
1–5 ratings.

### Download and prepare

One command downloads all three archives, verifies them, and writes the
prepared files:

```bash
scripts/prepare_datasets.sh              # all three datasets
scripts/prepare_datasets.sh ml-100k      # or any subset
```

The script:

1. downloads each archive into `data/downloads/`, skipping archives already
   there;
2. checks the archive's SHA-256 against the release listed below;
3. converts the original format (`u.data`, `ratings.dat` or `douban.mat`) into a
   tab-separated file with a header;
4. checks the user, item and interaction counts against the table above; and
5. writes `data/raw/<dataset>/interactions.tsv` and `stats.json`. The latter
   records the counts, source URL and checksum.

| Dataset | Archive | SHA-256 |
|---|---|---|
| ML-100K | `ml-100k.zip` | `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229` |
| ML-1M | `ml-1m.zip` | `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` |
| Douban | `Semantic_Path.zip` | `eed869b1ebf16d9d3178a3885a3e056d51d4839292114a84edc8fbd6f791259d` |

On a machine without internet access, copy the archives into `data/downloads/`
and run the same script, or convert a single archive directly:

```bash
sps prepare-data --dataset douban --archive data/downloads/Semantic_Path.zip
```

`--no-verify` skips both the checksum and the count check. Use it only for a
deliberately modified release.

`PYTHON`, `DOWNLOAD_DIR` and `DATA_ROOT` override the interpreter and both
directories. `data/` is git-ignored, and no dataset is redistributed with this
repository.

### File format

```text
user_id   item_id   rating   timestamp
196       242       3        881250949
```

Any CSV or TSV file with `user_id` and `item_id` columns can be used. IDs are
read as strings and mapped to dense indices in sorted order. `rating` is kept
for reference, but the loader binarizes interactions. `timestamp` is optional.
To add another dataset, write `data/raw/<name>/interactions.tsv` (or `.csv`) and
add `<name>` to `data.datasets` in the configuration.

### Notes for Douban

- **No timestamps.** The release has none, so the loader uses row order (sorted
  by user ID, then item ID) as a time proxy. Detector skills that rely on rating
  times therefore see no real temporal signal on Douban.
- **Larger attack budget.** Douban uses a larger fake-profile budget:
  `profile_budget_douban: 50`, against 30 for MovieLens.
- **Memory.** Interactions are held as dense user × item matrices. Douban needs
  roughly 2 GB for the interaction and timestamp matrices, ML-1M about 270 MB.

## 4. Reproducing the paper

```bash
scripts/prepare_datasets.sh
sps calibrate --config configs/paper.yaml --output artifacts/calibration/profiles.json
sps preflight --config configs/paper.yaml
python scripts/run_all.py --config configs/paper.yaml
python scripts/build_report.py --results artifacts/results --output artifacts
```

1. **Prepare the datasets** (section 3).
2. **Calibrate** the offline skill profiles (App. E of the supplement).
   `sps calibrate` writes `splits.json` next to the profile file. The split file
   holds the targets of each split, the seed prefixes and every run:
   - targets exclude the clean top-50 items and items with fewer than five
     interactions;
   - 15 candidates are drawn per popularity quartile and assigned 60/20/20 to
     calibration, validation and test by SHA-256 order;
   - 5 further targets per dataset are reserved for evaluation.

   Each run is an adaptive episode of `rounds_per_run` rounds. The fitted fields
   come from the calibration split only:
   - θ<sup>auc</sup> is a gradient-boosted regressor over the regime descriptor;
   - ρ is fitted from each run's AUC decline relative to its first round;
   - Σ is the Pearson correlation of skill scores.

   The test split is scored once, and the held-out error is stored as `test_mae`
   in the profile file.

   The sample-size study needs profiles calibrated with 1,000, 5,000, 20,000 and
   100,000 runs (`--runs <n>`), saved to `calibration.profile_paths_by_runs`. The
   leave-one-out transfer study needs one profile per held-out factor, fitted with
   `--exclude dataset=ml-1m` (or `victim=…`, `attack=…`) and listed under
   `calibration.profile_paths_loo`. At paper scale (20,000 runs × 200 rounds)
   calibration is by far the most expensive step.
3. **Run preflight.** It checks datasets, calibration profiles, PyTorch and LLM
   credentials, and exits non-zero if anything required is missing.
4. **Run the benchmark grid.** `configs/paper.yaml` runs ML-100K, ML-1M and
   Douban with victims GMF, LightGCN and XSimGCL, nine attacks and eight
   defenses. Each cell has 25 episodes: seeds 2026–2030 × the 5 reserved target
   items, with one target per episode. Deep-dive experiments use the headline
   cell (ML-1M, LightGCN).
   - **Labels.** Ground truth is used only for metrics. Each round the platform
     audits each flagged user with probability `audit_fraction` (*a*), and
     Skeptical Hold reads only those audit outcomes plus decoy hits.
   - **Hit rate.** Post-defense HR@50 is computed once per episode: every user
     flagged in any round is removed and the victim is re-trained.
5. **Build the report.** Figures and LaTeX tables are generated from the raw
   records, never from hard-coded paper values.

Each result directory contains `records.json` and `manifest.json`. The manifest
records the resolved configuration, package versions, seed, platform and source
revision.

For an exact numerical comparison with the paper, use the same prepared data,
the five declared seeds, the full calibration panel, matching victim
checkpoints, the same FPR cap and the same LLM checkpoint
(`qwen2.5-32b-instruct` in `configs/paper.yaml`).

| Mode | Data | Planner | Victim backend | Purpose |
|---|---|---|---|---|
| `smoke` (`configs/smoke.yaml`) | Generated | Deterministic | Spectral (fast) | CI and wiring checks |
| `benchmark` (`configs/paper.yaml`) | Section 3 datasets | LLM, validated | PyTorch (BPR GMF, LightGCN, XSimGCL) | Paper numbers |

The deterministic planner executes the published first-match strategy rules
directly. The LLM planner proposes a strategy, but its output must pass the same
candidate, role and budget validator before it runs.

## 5. Experiments and outputs

Run any experiment by name with `sps run --config <config> --experiment <name>`.
Outputs go to `artifacts/figures/` and `artifacts/tables/`. The `fig_*` and
`tab_*` names are the files the paper includes.

| Experiment | Main outputs |
|---|---|
| `detection-performance` | `tab_datasets.tex`, `tab_main_results.tex`, `tab_cross_victim.tex`, `downstream_impact.tex`, `tab_coverage_rationale.tex`, `tab_hr_drop.tex`, `tab_fpr.tex`, `tab_perseed.tex`, `tab_paired_bootstrap.tex`, `tab_surrogate_diagnostics.tex` |
| `adaptive-robustness` | `fig_adaptive.png` (includes AdaptiveMultiView), `adaptive_robustness.tex`, `tab_robustness_whitebox.tex` (includes the audit-fraction, oracle-trigger and no-SH rows) |
| `cross-cell-robustness` | `tab_robustness_crosscell.tex` |
| `component-ablation` | `tab_ablation.tex` |
| `prompt-sensitivity` | `tab_prompt_sensitivity.tex`, `tab_prompt_engineering.tex` |
| `hyperparameter-sensitivity` | `tab_hyperparam_sensitivity.tex` |
| `trigger-sensitivity` | `tab_trigger_sensitivity.tex` (θ<sub>b</sub>, κ, θ<sub>s</sub>, Δ<sub>F</sub> at 0.5×, 1× and 2× across five attacks) |
| `budget-sensitivity` | `fig_budget.png`, `budget_sensitivity.tex` (B ∈ {5, 10, 20, 30, 40, 41.6} ms, modeled charge and wall-clock) |
| `profile-heatmaps` | `fig_reliability_heatmap.png` (AUC per popularity quartile), `fig_complementarity_matrix.png` (pairwise correlation of skill scores) |
| `strategy-adaptivity` | `tab_strategy_adaptivity.tex` (reference-rule agreement, invalid-output rate, TDA share, F1) |
| `backbone-sensitivity` | `fig_llm_backbone.png` |
| `simulator-transfer` | `tab_simulator_transfer.tex` (with TDA fallback share; leave-one-out rows when configured) |
| `knowledge-lifecycle` | `tab_reusability.tex` |
| `compute-breakdown` | `tab_compute_breakdown.tex` (per-stage wall-clock and modeled charge, including uniform loading and TDA-only) |

The prompt, hyperparameter and simulator results are also combined into
`tab_sensitivity_combined.tex`. Method tables and the conceptual figures
(`tab_skill_catalogue.tex`, `tab_roles.tex`, `tab_notation.tex`,
`tab_novelty.tex`, `fig_overview3.png`, `fig_intro_demand_v3.png`) are written
on every report run. The reporter skips experiments that have no results, so
you can render a subset during development.

## 6. Scope

**Implemented:**

- Implicit-feedback loading, dataset preparation, deterministic splitting,
  target selection, and a synthetic fixture for tests.
- GMF, LightGCN and XSimGCL-compatible recommenders behind one interface.
- The evaluation attacker, plus Random, Average, Bandwagon, Probe, AUSH-like,
  GOAT-like, CLeaR-like and Hybrid profile generators.
- All twelve detector skills described in the paper.
- The calibration protocol of App. E: `splits.json`, regime-conditional
  reliability, per-round decay and complementarity, and held-out test error.
- Cost-aware greedy retrieval, plus the App. D diagnostics (monotone rounds and
  greedy-to-optimal ratio).
- The six defender roles and five dispatch strategies.
- Skeptical Hold driven by the observable proxy F1 of audits and decoy hits,
  with a bounded intercept re-fit.
- Evidence aggregation, propagation, trust updates and FPR-capped decisions.
- FAP, RDMA, GraphRfi-, DHAGCN-, SemanticShield- and LLM-MAD-proxies,
  MultiView, and AdaptiveMultiView behind one evaluation API.

**Stand-ins, not exact reproductions:**

- Baselines whose official code cannot be redistributed are clean-room
  implementations with compatible interfaces. Their names end in `-like`, and
  their metadata says so.
- The local Agent4SR- and CheatAgent-style generators exercise the same
  interfaces. They are not the original implementations. An exact third-party
  reproduction needs the official code or traces, and should not be presented
  otherwise.

**Not implemented:**

- The validation grid search of Table S3. Thresholds and weights are set in the
  configuration.
- The unconstrained-LLM ablation.
- A white-box attacker that reads SPS's offline artifacts. `white_box` only
  makes the simulated attacker adapt more sharply.
- The cohort flag of the knowledge-reusability study.
- A real validator score. The runner uses a placeholder that declines
  linearly.

## License

MIT. See [LICENSE](LICENSE). Datasets keep their original licenses and terms of
use.
