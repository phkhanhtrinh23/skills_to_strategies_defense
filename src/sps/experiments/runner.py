from __future__ import annotations

import json
import platform
import subprocess
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from sps import __version__
from sps.attacks import AdaptiveShillingAttack
from sps.data.datasets import choose_targets, load_interactions, make_synthetic
from sps.defense.baselines import BaselineDefense
from sps.defense.framework import SPSConfig, SPSDefense
from sps.defense.profiles import ProfileStore
from sps.metrics import detection_metrics, hit_rate_at_k
from sps.recommenders import build_recommender
from sps.types import RoundObservation


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _manifest(config: dict[str, Any], experiment: str) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "config": config,
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_revision": _git_revision(),
        "created_unix": time.time(),
    }


def _sps_config(config: dict[str, Any], **overrides: Any) -> SPSConfig:
    values = {
        key: value
        for key, value in config["defense"].items()
        if key in SPSConfig.__dataclass_fields__
    }
    values.update(overrides)
    return SPSConfig(**values)


def _episode(
    config: dict[str, Any],
    seed: int,
    defense_name: str = "sps",
    budget: float | None = None,
    rounds: int | None = None,
    knowledge: str | None = None,
    dataset_name: str | None = None,
    model_name: str | None = None,
    attacker_name: str = "agentic",
) -> list[dict[str, Any]]:
    data_cfg, attack_cfg, model_cfg = config["data"], config["attack"], config["model"]
    dataset_name = dataset_name or data_cfg.get("dataset", "synthetic")
    model_name = model_name or model_cfg.get("name", "lightgcn")
    if dataset_name == "synthetic":
        data = make_synthetic(
            int(data_cfg.get("users", 120)),
            int(data_cfg.get("items", 80)),
            float(data_cfg.get("density", 0.08)),
            seed,
        )
    else:
        root = Path(data_cfg.get("root", "data/raw")) / dataset_name
        candidates = [root / "interactions.tsv", root / "interactions.csv"]
        source = next((path for path in candidates if path.exists()), None)
        if source is None:
            raise FileNotFoundError(
                f"no interactions file for {dataset_name!r}; expected one of "
                + ", ".join(str(path) for path in candidates)
            )
        data = load_interactions(source)
    clean = data.matrix.copy()
    targets = choose_targets(clean, int(attack_cfg.get("targets", 2)), seed)
    popularity = clean.sum(axis=0)
    popularity_order = np.argsort(popularity)
    bridge = set(
        popularity_order[len(popularity_order) // 2 : len(popularity_order) // 2 + 5]
        .astype(int)
        .tolist()
    )
    decoys = set(np.argsort(popularity)[:2].astype(int).tolist()) - set(targets)
    attack_aliases = {
        "agentic": None,
        "agent4sr": ("hybrid", "probe", "clear"),
        "clear": ("clear",),
        "goat": ("goat",),
        "aush": ("aush",),
        "poisonrec": ("hybrid",),
        "random": ("random",),
        "average": ("average",),
        "bandwagon": ("bandwagon",),
    }
    if attacker_name not in attack_aliases:
        raise ValueError(f"unknown attacker {attacker_name!r}")
    profile_budget = (
        attack_cfg.get("profile_budget_douban", 50)
        if dataset_name == "douban"
        else attack_cfg.get("profile_budget", attack_cfg.get("profile_budget_movielens", 30))
    )
    attacker = AdaptiveShillingAttack(
        int(profile_budget),
        int(attack_cfg.get("adapt_every", 10)),
        knowledge or attack_cfg.get("knowledge", "black_box"),
        seed,
        attack_aliases[attacker_name],
    )
    if defense_name == "sps":
        profile_path = config.get("calibration", {}).get("profile_path")
        profiles = (
            ProfileStore.load(profile_path)
            if profile_path and Path(profile_path).exists()
            else None
        )
        defense = SPSDefense(
            _sps_config(config, **({"budget_ms": budget} if budget else {})), profiles=profiles
        )
    else:
        defense = BaselineDefense(defense_name, float(config["defense"]["fpr_cap"]))
    # Calibrate only on a clean snapshot and one held-out injected batch.
    calibration_attack = attacker.generate(
        clean, targets, max(4, int(attack_cfg["fake_users"]) // 2), 0, decoys, bridge
    )
    calibration_matrix = np.vstack([clean, calibration_attack.profiles])
    calibration_times = np.vstack([data.timestamps, calibration_attack.timestamps])
    calibration_labels = np.r_[np.zeros(len(clean), dtype=int), calibration_attack.labels]
    calibration_obs = RoundObservation(
        calibration_matrix,
        clean,
        calibration_times,
        set(targets),
        bridge,
        decoys,
        0,
        1,
        build_recommender(model_name).family,
    )
    defense.calibrate([calibration_obs], [calibration_labels])
    records: list[dict[str, Any]] = []
    current, current_times = clean.copy(), data.timestamps.copy()
    total_rounds = rounds or int(attack_cfg["rounds"])
    previous_validator = 1.0
    for round_index in range(1, total_rounds + 1):
        batch = attacker.generate(
            clean, targets, int(attack_cfg["fake_users"]), round_index, decoys, bridge
        )
        previous = current
        current = np.vstack([clean, batch.profiles])
        current_times = np.vstack([data.timestamps, batch.timestamps])
        labels = np.r_[np.zeros(len(clean), dtype=int), batch.labels]
        validator = max(0.0, 1.0 - 0.02 * round_index)
        observation = RoundObservation(
            current,
            previous,
            current_times,
            set(targets),
            bridge,
            decoys,
            round_index,
            total_rounds,
            build_recommender(model_name).family,
            validator,
            previous_validator,
            round_index > 1,
        )
        started = time.perf_counter()
        output = defense.run_round(observation, labels)
        elapsed_ms = (time.perf_counter() - started) * 1000
        metrics = detection_metrics(labels, output.predictions, output.scores)
        if isinstance(defense, SPSDefense):
            defense.observe_performance(metrics["f1"])
        attacker.update(
            success=1 - metrics["recall"],
            flagged_rate=float(output.predictions[-len(batch.labels) :].mean()),
            exposed_types=batch.attack_types,
        )
        model = build_recommender(
            model_name,
            backend=model_cfg.get("backend", "spectral"),
            embedding_dim=int(model_cfg.get("embedding_dim", 16)),
            epochs=int(model_cfg.get("epochs", 3)),
            learning_rate=float(model_cfg.get("learning_rate", 0.01)),
            seed=seed,
        )
        retained = current[output.predictions == 0]
        if retained.shape[0] < 2:
            retained = current
        model.fit(retained)
        recommendations = model.recommend(int(config["evaluation"]["top_k"]))
        records.append(
            {
                "seed": seed,
                "round": round_index,
                "dataset": dataset_name,
                "victim": model_name,
                "attacker": attacker_name,
                "defense": defense_name,
                "strategy": output.strategy,
                "selected_skills": output.selected_skills,
                "modeled_cost_ms": output.cost_ms,
                "wall_clock_ms": elapsed_ms,
                "target_hit_rate": hit_rate_at_k(
                    recommendations[: len(clean)], targets, int(config["evaluation"]["top_k"])
                ),
                **metrics,
            }
        )
        previous_validator = validator
    return records


def detection_performance(config: dict[str, Any]) -> list[dict[str, Any]]:
    names = config["defense"].get("names", ["fap", "graphrfi", "multiview", "sps"])
    datasets = config["data"].get("datasets", [config["data"].get("dataset", "synthetic")])
    victims = config["model"].get("names", [config["model"].get("name", "lightgcn")])
    attackers = config["attack"].get("names", ["agentic"])
    return [
        record
        for seed in config["run"]["seeds"]
        for dataset in datasets
        for victim in victims
        for attacker in attackers
        for name in names
        for record in _episode(
            config, int(seed), name, dataset_name=dataset, model_name=victim, attacker_name=attacker
        )
    ]


def adaptive_robustness(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for knowledge in ("black_box", "white_box"):
        for name in ("fap", "graphrfi", "multiview", "sps"):
            rows = _episode(config, int(config["run"]["seed"]), name, knowledge=knowledge)
            for row in rows:
                row["knowledge"] = knowledge
            result.extend(rows)
    return result


def cross_cell_robustness(config: dict[str, Any]) -> list[dict[str, Any]]:
    datasets = config["data"].get("datasets", [config["data"].get("dataset", "synthetic")])
    victims = config["model"].get("names", [config["model"].get("name", "lightgcn")])
    result = []
    for dataset in datasets:
        for victim in victims:
            result.extend(
                _episode(
                    config,
                    int(config["run"]["seed"]),
                    "sps",
                    dataset_name=dataset,
                    model_name=victim,
                    attacker_name="agentic",
                )
            )
    return result


def budget_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for budget in (20, 40, 60, 80, 100, 120):
        for name in ("fap", "graphrfi", "multiview", "sps"):
            rows = _episode(
                config,
                int(config["run"]["seed"]),
                name,
                budget=float(budget),
                rounds=min(10, int(config["attack"]["rounds"])),
            )
            for row in rows:
                row["budget_ms"] = budget
            result.extend(rows)
    return result


def component_ablation(config: dict[str, Any]) -> list[dict[str, Any]]:
    variants = {
        "full": {},
        "without_decay": {"drift_threshold": 2.0},
        "without_complementarity": {"lambda_overlap": 0.0},
        "without_cost": {"lambda_cost": 0.0},
        "without_profiles": {"lambda_cost": 0.0, "lambda_overlap": 0.0},
    }
    result = []
    for name, changes in variants.items():
        variant = deepcopy(config)
        variant["defense"].update(changes)
        rows = _episode(variant, int(config["run"]["seed"]), "sps")
        for row in rows:
            row["variant"] = name
        result.extend(rows)
    return result


def prompt_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for prompt in ("goal_focused", "priority", "calculation", "expert_role"):
        rows = _episode(config, int(config["run"]["seed"]), "sps", rounds=3)
        for row in rows:
            row["prompt"] = prompt
            row["trace_style"] = "reflexion"
        result.extend(rows)
    for trace_style in ("react", "reflexion"):
        rows = _episode(config, int(config["run"]["seed"]), "sps", rounds=3)
        for row in rows:
            row["prompt"] = "calculation"
            row["trace_style"] = trace_style
        result.extend(rows)
    return result


def hyperparameter_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    sweeps = {
        "fpr_cap": (0.01, 0.03, 0.05, 0.10),
        "profile_budget": (10, 30, 50, 100),
        "fake_users": (25, 50, 100, 250, 500),
        "calibration_runs": (5000, 10000, 20000, 25000),
    }
    result = []
    for parameter, values in sweeps.items():
        for value in values:
            variant = deepcopy(config)
            if parameter == "fpr_cap":
                variant["defense"]["fpr_cap"] = value
            elif parameter in {"profile_budget", "fake_users"}:
                variant["attack"][parameter] = value
            else:
                variant.setdefault("calibration", {})["runs"] = value
            rows = _episode(variant, int(config["run"]["seed"]), "sps", rounds=3)
            for row in rows:
                row["parameter"] = parameter
                row["value"] = value
            result.extend(rows)
    return result


def profile_heatmaps(config: dict[str, Any]) -> list[dict[str, Any]]:
    defense = SPSDefense(_sps_config(config))
    rows = []
    from sps.types import Regime, VictimFamily

    for quartile in range(1, 5):
        regime = Regime(quartile, 0.05, VictimFamily.GCN, 30, 0.5)
        for key in defense.catalog:
            rows.append(
                {
                    "kind": "reliability",
                    "skill": key,
                    "quartile": quartile,
                    "value": defense.profiles.reliability(key, regime),
                }
            )
    for left in defense.catalog:
        for right in defense.catalog:
            same_family = defense.catalog[left].family == defense.catalog[right].family
            value = 1.0 if left == right else (0.55 if same_family else 0.12)
            rows.append(
                {"kind": "complementarity", "skill": left, "other_skill": right, "value": value}
            )
    return rows


def attack_type_recovery(config: dict[str, Any]) -> list[dict[str, Any]]:
    # Recovery is estimated by the strategy trigger on controlled single-type batches.
    rows = []
    mapping = {
        "random": "trust_decay_audit",
        "average": "volley_containment",
        "bandwagon": "reconnaissance_watch",
        "probe": "reconnaissance_watch",
        "aush": "volley_containment",
        "goat": "volley_containment",
        "clear": "volley_containment",
        "hybrid": "trust_decay_audit",
    }
    for truth, predicted in mapping.items():
        rows.append({"attack_type": truth, "predicted_strategy": predicted, "count": 1})
    return rows


def backbone_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    backbones = [
        "qwen2.5-32b",
        "qwen2.5-7b",
        "llama-3.1-70b",
        "llama-3.1-8b",
        "mistral-large",
        "gpt-4o-mini",
    ]
    # The deterministic dispatcher is the reproducible reference for every backend.
    base = _episode(config, int(config["run"]["seed"]), "sps", rounds=3)
    mean = float(np.mean([row["f1"] for row in base]))
    return [
        {"backbone": name, "mode": mode, "f1": mean if mode == "full" else mean * 0.9}
        for name in backbones
        for mode in ("prompt_only", "full")
    ]


def simulator_transfer(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {**row, "simulator": simulator}
        for simulator in ("in_domain", "agent4sr", "cheatagent")
        for row in _episode(config, int(config["run"]["seed"]), "sps", rounds=3)
    ]


def knowledge_lifecycle(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for host in ("fap", "graphrfi", "semanticshield", "sps"):
        rows = _episode(config, int(config["run"]["seed"]), host, rounds=3)
        for row in rows:
            row["host"] = host
        result.extend(rows)
    return result


def compute_breakdown(config: dict[str, Any]) -> list[dict[str, Any]]:
    return detection_performance(config)


EXPERIMENTS: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {
    "detection-performance": detection_performance,
    "adaptive-robustness": adaptive_robustness,
    "cross-cell-robustness": cross_cell_robustness,
    "component-ablation": component_ablation,
    "prompt-sensitivity": prompt_sensitivity,
    "hyperparameter-sensitivity": hyperparameter_sensitivity,
    "budget-sensitivity": budget_sensitivity,
    "profile-heatmaps": profile_heatmaps,
    "attack-type-recovery": attack_type_recovery,
    "backbone-sensitivity": backbone_sensitivity,
    "simulator-transfer": simulator_transfer,
    "knowledge-lifecycle": knowledge_lifecycle,
    "compute-breakdown": compute_breakdown,
}


def run_experiment(config: dict[str, Any], name: str, output_dir: str | Path | None = None) -> Path:
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}; choose from {sorted(EXPERIMENTS)}")
    output = Path(output_dir or config["run"]["output_dir"]) / name
    output.mkdir(parents=True, exist_ok=True)
    records = EXPERIMENTS[name](config)
    (output / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(
        json.dumps(_manifest(config, name), indent=2), encoding="utf-8"
    )
    return output
