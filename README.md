# SPS: Skills-Profiles-Strategies defense

This is the reference implementation for an adaptive defense against shilling
attacks in recommender systems. SPS selects complementary detector skills under
a per-round compute budget, changes strategy with the observable attack phase,
and decays or refreshes skill reliability as an attacker adapts.

The repository also implements an attack method to test the defense. It is an
evaluation component, not the contribution of this package.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Install `.[torch]` for GPU-backed victim models and `.[llm]` only when an LLM
planner is desired. The deterministic planner is the default and requires no
network access or credentials.

## Quick validation

```bash
pytest
sps validate-config --config configs/smoke.yaml
sps run --config configs/smoke.yaml --experiment detection-performance
sps report --results artifacts/results --output artifacts
```

The smoke configuration creates its own dataset. A benchmark run expects
standard interaction files under `data/raw/<dataset>/`; see
`docs/DATASETS.md`. Paths in configuration files are repository-relative and
can be overridden with command-line flags.

To exercise SPS with the separately provided attack implementation, make that
package importable in the active environment and run:

```bash
pytest tests/test_agas_attack_integration.py -v
```

The integration drives its real coordinator, workers, action sanitization,
memory, recommender environment, and episode runner with an offline deterministic
completion stub. No API credentials or network calls are required. If the
optional attack package is absent, this single integration test is skipped.

## Reproduce the paper artifacts

```bash
python scripts/run_all.py --config configs/paper.yaml
python scripts/build_report.py --results artifacts/results --output artifacts
```

Before the benchmark grid, fit the paper's offline skill profiles:

```bash
sps calibrate --config configs/paper.yaml --output artifacts/calibration/profiles.json
```

Individual experiments have descriptive names rather than paper section
numbers:

- `detection-performance`
- `adaptive-robustness`
- `cross-cell-robustness`
- `component-ablation`
- `prompt-sensitivity`
- `hyperparameter-sensitivity`
- `budget-sensitivity`
- `profile-heatmaps`
- `attack-type-recovery`
- `backbone-sensitivity`
- `simulator-transfer`
- `knowledge-lifecycle`
- `compute-breakdown`

Every result directory contains `manifest.json` with the resolved configuration,
package versions, seed, platform, and source revision. Figures and LaTeX tables
are generated from raw result records, never from hard-coded paper values.

See [SCOPE.md](SCOPE.md) for the exact implementation boundary and
[docs/REPRODUCING.md](docs/REPRODUCING.md) for the full workflow. The mapping
from named experiments to paper artifacts is in [docs/ARTIFACTS.md](docs/ARTIFACTS.md).
