from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from sps.attacks import AdaptiveShillingAttack
from sps.attacks.agentic import ATTACK_TYPES
from sps.data.datasets import InteractionData, load_interactions, make_synthetic
from sps.data.splits import run_manifest, target_splits, write_splits
from sps.defense.profiles import ProfileStore, estimate_decay_rate
from sps.defense.skills import SkillCatalog
from sps.recommenders import build_recommender
from sps.types import RoundObservation


def load_dataset(config: dict[str, Any], dataset: str, seed: int) -> InteractionData:
    data_config = config["data"]
    if dataset == "synthetic":
        return make_synthetic(
            int(data_config.get("users", 120)),
            int(data_config.get("items", 80)),
            float(data_config.get("density", 0.08)),
            seed,
        )
    root = Path(data_config.get("root", "data/raw")) / dataset
    source = next(
        (path for path in (root / "interactions.tsv", root / "interactions.csv") if path.exists()),
        None,
    )
    if source is None:
        raise FileNotFoundError(
            f"no interactions file for {dataset!r}; run scripts/prepare_datasets.sh"
        )
    return load_interactions(source)


def configured_datasets(config: dict[str, Any]) -> list[str]:
    data = config["data"]
    return list(data.get("datasets", [data.get("dataset", "synthetic")]))


def configured_victims(config: dict[str, Any]) -> list[str]:
    model = config["model"]
    return list(model.get("names", [model.get("name", "lightgcn")]))


def bridge_and_decoys(clean: np.ndarray, targets: list[int]) -> tuple[set[int], set[int]]:
    """Bridge set (Alg. S1) and decoy set (Alg. S3) fixed for the episode."""
    order = np.argsort(clean.sum(axis=0), kind="stable")
    middle = len(order) // 2
    bridge = set(order[middle : middle + 5].astype(int).tolist())
    decoys = set(order[:2].astype(int).tolist()) - set(targets)
    return bridge, decoys


def _episode_aucs(
    data: InteractionData,
    run: dict[str, Any],
    rounds: int,
    fake_users: int,
    batch_size: int,
    allowed_types: tuple[str, ...],
    catalog: SkillCatalog,
    keep_scores: bool,
) -> tuple[list[tuple[int, Any, dict[str, float], dict[str, float]]], list[dict[str, np.ndarray]]]:
    """Run one adaptive calibration episode.

    Returns, per round, (beta, regime, AUC per skill, the run's first-round AUC per
    skill). Every skill scores every round, so beta = t - 1.
    """
    rng = np.random.default_rng(run["seed"])
    rows = rng.choice(len(data.matrix), min(batch_size, len(data.matrix)), replace=False)
    clean, clean_times = data.matrix[rows], data.timestamps[rows]
    target = data.item_ids.index(run["target"])
    bridge, decoys = bridge_and_decoys(clean, [target])
    attacker = AdaptiveShillingAttack(run["budget"], seed=run["seed"], allowed_types=allowed_types)
    family = build_recommender(run["victim"]).family
    previous = clean
    observed, score_records = [], []
    for round_index in range(1, rounds + 1):
        batch = attacker.generate(clean, [target], fake_users, round_index, decoys, bridge)
        matrix = np.vstack([clean, batch.profiles])
        observation = RoundObservation(
            matrix,
            previous,
            np.vstack([clean_times, batch.timestamps]),
            {target},
            bridge,
            decoys,
            round_index,
            rounds,
            family,
        )
        labels = np.r_[np.zeros(len(clean), dtype=int), batch.labels]
        scores = catalog.score_all(observation)
        aucs = {key: float(roc_auc_score(labels, values)) for key, values in scores.items()}
        first = observed[0][2] if observed else aucs
        observed.append((round_index - 1, observation.regime(), aucs, first))
        if keep_scores:
            score_records.append(scores)
        # The calibration attacker adapts to the full catalog's flags (top-alpha mean score).
        mean_score = np.mean(np.stack(list(scores.values())), axis=0)
        flagged = mean_score > np.quantile(mean_score, 0.95)
        attacker.update(
            success=1 - float(flagged[len(clean) :].mean()),
            flagged_rate=float(flagged[len(clean) :].mean()),
            exposed_types=batch.attack_types,
        )
        previous = matrix
    return observed, score_records


def calibrate_profiles(
    config: dict[str, Any], output: str | Path, exclude: dict[str, str] | None = None
) -> Path:
    """Fit theta_auc (gradient boosting), rho (per-round decay) and Sigma on calibration runs.

    Runs follow ``splits.json`` (App. E). Only the calibration split is used for
    fitting; the test split is used once for the held-out profile error. ``exclude``
    drops one factor (``attack``, ``victim`` or ``dataset``) for leave-one-out transfer.
    """
    exclude = exclude or {}
    seed = int(config["run"]["seed"])
    calibration = config.get("calibration", {})
    datasets = [d for d in configured_datasets(config) if d != exclude.get("dataset")]
    victims = [v for v in configured_victims(config) if v != exclude.get("victim")]
    allowed = tuple(t for t in ATTACK_TYPES if t != exclude.get("attack"))
    data = {dataset: load_dataset(config, dataset, seed) for dataset in datasets}
    targets = {
        dataset: target_splits(dataset, value.matrix, value.item_ids)
        for dataset, value in data.items()
    }
    budgets = calibration.get("budgets", {"movielens": [10, 30, 50], "douban": [20, 50, 100]})
    manifest = run_manifest(targets, int(calibration.get("runs", 20000)), victims, budgets)
    destination = Path(output)
    write_splits(destination.with_name("splits.json"), targets, manifest)

    rounds = int(calibration.get("rounds_per_run", 200))
    fake_users = int(config["attack"].get("fake_users", 50))
    batch_size = int(calibration.get("batch_size", 4096))
    history_cap = int(calibration.get("history_cap", 20000))
    catalog = SkillCatalog()
    store = ProfileStore(catalog.keys())
    # One bounded reservoir of rounds feeds both the theta history and the rho fit,
    # so the saved JSON stays small and reloading reproduces the fitted regressor.
    reservoir_rng = np.random.default_rng(seed)
    reservoir: list[tuple[int, Any, dict[str, float], dict[str, float]]] = []
    seen = 0
    correlation_records: list[dict[str, np.ndarray]] = []
    for run in manifest["calibration"]:
        observed, scores = _episode_aucs(
            data[run["dataset"]],
            run,
            rounds,
            fake_users,
            batch_size,
            allowed,
            catalog,
            len(correlation_records) < 128,
        )
        correlation_records.extend(scores[: 128 - len(correlation_records)])
        for term in observed:
            seen += 1
            if len(reservoir) < history_cap:
                reservoir.append(term)
            else:
                slot = int(reservoir_rng.integers(0, seen))
                if slot < history_cap:
                    reservoir[slot] = term
    for key, profile in store.profiles.items():
        profile.history_x = [regime.vector() for _, regime, _, _ in reservoir]
        profile.history_auc = [aucs[key] for _, _, aucs, _ in reservoir]
        profile.fit()
        # rho is read off each run's own AUC trajectory relative to its first round.
        # theta(x) cannot serve as the reference: x contains t/T, which is collinear
        # with beta = t - 1 in calibration, so the regressor would absorb the decay.
        ratios = [(beta, aucs[key] / max(first[key], 1e-6)) for beta, _, aucs, first in reservoir]
        profile.decay_rate = estimate_decay_rate(ratios)
    store.fit_complementarity(correlation_records)

    test_errors: dict[str, list[float]] = {key: [] for key in catalog}
    for run in manifest["test"]:
        observed, _ = _episode_aucs(
            data[run["dataset"]], run, rounds, fake_users, batch_size, allowed, catalog, False
        )
        for _, regime, aucs, _ in observed:
            for key, auc in aucs.items():
                test_errors[key].append(abs(store.profiles[key].predicted_auc(regime) - auc))
    store.metadata = {
        "exclude": exclude,
        "calibration_runs": len(manifest["calibration"]),
        "test_runs": len(manifest["test"]),
        "rounds_per_run": rounds,
        "test_mae": {key: float(np.mean(v)) if v else None for key, v in test_errors.items()},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    store.save(destination)
    return destination
