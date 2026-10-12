"""Calibration, validation, test and evaluation splits of App. E.

Targets exclude the clean top-50 items and items with fewer than five
interactions. Fifteen candidates are sampled per popularity quartile and assigned
60/20/20 to calibration/validation/test by a fixed SHA-256 ordering; five further
targets are reserved for evaluation. Runs cycle over targets, victims and
attacker budgets with seeds drawn from per-split prefixes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SEED_PREFIXES = {"calibration": 100000, "validation": 200000, "test": 300000}
SPLIT_SHARES = {"calibration": 0.6, "validation": 0.2, "test": 0.2}
EVALUATION_SEEDS = (2026, 2027, 2028, 2029, 2030)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def item_quartiles(matrix: np.ndarray) -> np.ndarray:
    """Popularity quartile per item (1 long-tail, 4 head) by clean-degree rank."""
    degree = matrix.sum(axis=0)
    rank = np.argsort(np.argsort(degree, kind="stable"), kind="stable")
    return np.minimum(4, rank * 4 // max(1, len(degree)) + 1).astype(int)


def target_splits(
    dataset: str,
    matrix: np.ndarray,
    item_ids: list[str],
    *,
    per_quartile: int = 15,
    evaluation_targets: int = 5,
    exclude_top: int = 50,
    min_interactions: int = 5,
) -> dict[str, list[str]]:
    """Return dataset-native target IDs per split."""
    degree = matrix.sum(axis=0)
    # Small test fixtures cannot spare the top 50; real datasets (N >= 1,682) are unaffected.
    exclude_top = min(exclude_top, len(degree) // 5)
    top = set(np.argsort(-degree, kind="stable")[:exclude_top].tolist())
    eligible = [i for i in range(len(degree)) if i not in top and degree[i] >= min_interactions]
    if not eligible:  # tiny fixtures: fall back to any interacted item
        eligible = [i for i in range(len(degree)) if degree[i] > 0]
    quartile = item_quartiles(matrix)
    rng = np.random.default_rng(int(_digest(dataset)[:8], 16))
    candidates: list[int] = []
    for q in range(1, 5):
        pool = [i for i in eligible if quartile[i] == q]
        take = min(per_quartile, len(pool))
        candidates.extend(rng.choice(pool, take, replace=False).tolist() if take else [])
    rest = [i for i in eligible if i not in set(candidates)] or candidates
    reserved = rng.choice(rest, min(evaluation_targets, len(rest)), replace=False).tolist()
    ordered = sorted(candidates, key=lambda i: _digest(f"{dataset}:{item_ids[i]}"))
    calibration_end = round(len(ordered) * SPLIT_SHARES["calibration"])
    validation_end = calibration_end + round(len(ordered) * SPLIT_SHARES["validation"])
    return {
        "calibration": [item_ids[i] for i in ordered[:calibration_end]],
        "validation": [item_ids[i] for i in ordered[calibration_end:validation_end]],
        "test": [item_ids[i] for i in ordered[validation_end:]],
        "evaluation": [item_ids[i] for i in reserved],
    }


def run_manifest(
    targets: dict[str, dict[str, list[str]]],
    total_runs: int,
    victims: list[str],
    budgets: dict[str, list[int]],
) -> dict[str, list[dict[str, Any]]]:
    """Enumerate runs per split: datasets share each split's runs as evenly as possible."""
    datasets = list(targets)
    manifest: dict[str, list[dict[str, Any]]] = {}
    for split, share in SPLIT_SHARES.items():
        count = round(total_runs * share)
        runs = []
        for index in range(count):
            dataset = datasets[index % len(datasets)]
            pool = targets[dataset][split]
            if not pool:
                continue
            serial = index // len(datasets)
            grid = budgets["douban" if dataset == "douban" else "movielens"]
            runs.append(
                {
                    "dataset": dataset,
                    "target": pool[serial % len(pool)],
                    "victim": victims[serial % len(victims)],
                    "budget": int(grid[(serial // len(victims)) % len(grid)]),
                    "seed": SEED_PREFIXES[split] + index,
                }
            )
        manifest[split] = runs
    return manifest


def write_splits(
    path: str | Path,
    targets: dict[str, dict[str, list[str]]],
    manifest: dict[str, list[dict[str, Any]]],
) -> Path:
    payload = {
        "seed_prefixes": SEED_PREFIXES,
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "targets": targets,
        "run_counts": {
            split: {dataset: sum(run["dataset"] == dataset for run in runs) for dataset in targets}
            for split, runs in manifest.items()
        },
        "runs": manifest,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return destination
