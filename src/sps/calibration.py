from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sps.attacks import AdaptiveShillingAttack
from sps.data.datasets import choose_targets, load_interactions, make_synthetic
from sps.defense.profiles import ProfileStore
from sps.defense.skills import SkillCatalog
from sps.recommenders import build_recommender
from sps.types import RoundObservation


def calibrate_profiles(config: dict[str, Any], output: str | Path) -> Path:
    """Fit regime reliability, decay observations, and score complementarity.

    Calibration uses bounded user batches so the configured simulator run count
    does not require materializing all matrices at once.
    """
    seed = int(config["run"]["seed"])
    rng = np.random.default_rng(seed)
    data_config = config["data"]
    dataset = data_config.get("dataset", data_config.get("datasets", ["synthetic"])[0])
    if dataset == "synthetic":
        data = make_synthetic(
            int(data_config.get("users", 120)),
            int(data_config.get("items", 80)),
            float(data_config.get("density", 0.08)),
            seed,
        )
    else:
        root = Path(data_config.get("root", "data/raw")) / dataset
        source = next(
            (
                path
                for path in (root / "interactions.tsv", root / "interactions.csv")
                if path.exists()
            ),
            None,
        )
        if source is None:
            raise FileNotFoundError(
                f"interaction file not found for calibration dataset {dataset!r}"
            )
        data = load_interactions(source)
    calibration = config.get("calibration", {})
    run_count = int(calibration.get("runs", 20000))
    batch_size = min(int(calibration.get("batch_size", 4096)), len(data.matrix))
    fake_users = int(config["attack"].get("fake_users", 50))
    profile_budget = int(
        config["attack"].get("profile_budget_movielens", config["attack"].get("profile_budget", 30))
    )
    catalog = SkillCatalog()
    store = ProfileStore(catalog.keys())
    correlation_records: list[dict[str, np.ndarray]] = []
    victim_names = config["model"].get("names", [config["model"].get("name", "lightgcn")])
    for run_index in range(run_count):
        clean_indices = rng.choice(len(data.matrix), batch_size, replace=False)
        clean = data.matrix[clean_indices]
        clean_times = data.timestamps[clean_indices]
        quartile = run_index % 4 + 1
        targets = choose_targets(
            clean, int(config["attack"].get("targets", 5)), seed + run_index, quartile
        )
        popularity_order = np.argsort(clean.sum(axis=0))
        decoys = set(popularity_order[:2].astype(int).tolist()) - set(targets)
        bridge = set(popularity_order[len(popularity_order) // 2 :][:5].astype(int).tolist())
        attacker = AdaptiveShillingAttack(profile_budget, seed=seed + run_index)
        batch = attacker.generate(clean, targets, fake_users, run_index + 1, decoys, bridge)
        matrix = np.vstack([clean, batch.profiles])
        timestamps = np.vstack([clean_times, batch.timestamps])
        labels = np.r_[np.zeros(len(clean), dtype=int), batch.labels]
        victim = victim_names[run_index % len(victim_names)]
        observation = RoundObservation(
            matrix,
            clean,
            timestamps,
            set(targets),
            bridge,
            decoys,
            run_index + 1,
            run_count,
            build_recommender(victim).family,
        )
        scores = catalog.score_all(observation)
        regime = observation.regime()
        for key, values in scores.items():
            store.profiles[key].observe(regime, labels, values)
        if len(correlation_records) < 128:
            correlation_records.append(scores)
    for profile in store.profiles.values():
        profile.refit()
    store.fit_complementarity(correlation_records)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    store.save(destination)
    return destination
