# SPS: Skills–Profiles–Strategies Defense

SPS is an adaptive defense against shilling attacks on recommender systems. Each round it picks a complementary set of detector *skills* under a compute budget, tracks regime-conditional reliability *profiles* per skill, and switches dispatch *strategies* as the attack phase shifts. Reliability decays when the attacker adapts and refreshes when it doesn't.

The repo also ships an adaptive multi-phase attacker. It's only here to evaluate the defense, not a contribution of this package.

## Install

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Optional extras: `.[torch]` for the PyTorch victim models (GMF, LightGCN, XSimGCL), `.[llm]` for the LLM planner (needs `OPENAI_API_KEY`). The deterministic planner used by the smoke config needs neither.

## Quick start

Smoke mode generates its own data and runs offline in seconds:

```bash
pytest
sps validate-config --config configs/smoke.yaml
sps preflight --config configs/smoke.yaml
sps run --config configs/smoke.yaml --experiment detection-performance
sps report --results artifacts/results --output artifacts
```

This checks the pipeline is wired correctly and that every figure and table can be produced. It does **not** reproduce the published numbers; records that can't reach a real external dependency are marked `deterministic_smoke_control`.

To run SPS against the separately distributed attack package, make that package importable and run:

```bash
pytest tests/test_agas_attack_integration.py -v
```

This drives the attack's real coordinator, workers, sanitization, memory, environment and episode runner, with a deterministic stub standing in for the LLM. It's skipped when the attack package isn't installed.

## Datasets

Three public rating datasets. Ratings are treated as implicit feedback: every observed rating becomes a positive interaction, with no threshold or k-core filter.

| Dataset | Source | Users | Items | Interactions | Timestamps | Download |
|---|---|---:|---:|---:|:---:|---|
| ML-100K | MovieLens 100K | 943 | 1,682 | 100,000 | yes | [GroupLens](https://files.grouplens.org/datasets/movielens/ml-100k.zip) |
| ML-1M | MovieLens 1M | 6,040 | 3,706 | 1,000,209 | yes | [GroupLens](https://files.grouplens.org/datasets/movielens/ml-1m.zip) |
| Douban | Douban Movie (HIN) | 13,367 | 12,677 | 1,068,278 | no | [BUPT](http://shichuan.org/HIN_dataset.html) ([zip](http://shichuan.org/dataset/Semantic_Path.zip)) |

The Douban release is the one from Shi et al., *Semantic Path based Personalized Recommendation on Weighted HINs*, CIKM 2015; its `douban.mat` holds the 1–5 user–movie ratings.

One command downloads, verifies and prepares all three:

```bash
scripts/prepare_datasets.sh              # all three
scripts/prepare_datasets.sh ml-100k      # or a subset
```

It downloads into `data/downloads/` (skipping archives already there), checks each SHA-256 against the table below, converts the source format into a TSV with a header, verifies the user/item/interaction counts, and writes `data/raw/<dataset>/interactions.tsv` plus a `stats.json`.

| Dataset | Archive | SHA-256 |
|---|---|---|
| ML-100K | `ml-100k.zip` | `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229` |
| ML-1M | `ml-1m.zip` | `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` |
| Douban | `Semantic_Path.zip` | `eed869b1ebf16d9d3178a3885a3e056d51d4839292114a84edc8fbd6f791259d` |

Offline, copy the archives into `data/downloads/` and run the same script, or convert one directly:

```bash
sps prepare-data --dataset douban --archive data/downloads/Semantic_Path.zip
```

`--no-verify` skips both checks (use only for a deliberately modified release). `PYTHON`, `DOWNLOAD_DIR` and `DATA_ROOT` override the interpreter and directories. `data/` is git-ignored; no dataset is redistributed here.

### File format

```text
user_id   item_id   rating   timestamp
196       242       3        881250949
```

Any CSV/TSV with `user_id` and `item_id` works. IDs are read as strings and mapped to dense indices in sorted order. `rating` is kept for reference but the loader binarizes interactions; `timestamp` is optional. To add a dataset, write `data/raw/<name>/interactions.tsv` and add `<name>` to `data.datasets`.

### Douban notes

- **No timestamps.** The loader falls back to row order (user ID, then item ID), so time-dependent skills see no real temporal signal.
- **Larger attack budget:** `profile_budget_douban: 50`, versus 30 for MovieLens.
- **Memory.** Interactions are dense user × item matrices — roughly 2 GB for Douban, 270 MB for ML-1M.

## Reproducing the paper

```bash
scripts/prepare_datasets.sh
sps calibrate --config configs/paper.yaml --output artifacts/calibration/profiles.json
sps preflight --config configs/paper.yaml
python scripts/run_all.py --config configs/paper.yaml
python scripts/build_report.py --results artifacts/results --output artifacts
```

## License

MIT. See [LICENSE](LICENSE). Datasets keep their original licenses.
