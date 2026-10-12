from __future__ import annotations

import json
import platform
import subprocess
import time
from collections.abc import Callable
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from sps import __version__
from sps.attacks import AdaptiveShillingAttack
from sps.attacks.agentic import ATTACK_TYPES
from sps.calibration import bridge_and_decoys, configured_datasets, configured_victims, load_dataset
from sps.data.datasets import InteractionData
from sps.data.splits import item_quartiles, target_splits
from sps.defense.baselines import AdaptiveMultiViewDefense, BaselineDefense, NoDefense
from sps.defense.framework import SPSConfig, SPSDefense
from sps.defense.profiles import ProfileStore
from sps.defense.skills import SkillCatalog
from sps.defense.strategies import dispatch
from sps.metrics import detection_metrics, hit_rate_at_k
from sps.recommenders import build_recommender
from sps.types import PlatformFeedback, Regime, RoundObservation

ATTACK_ALIASES: dict[str, tuple[str, ...] | None] = {
    "agentic": None,
    "agent4sr": ("hybrid", "probe", "clear"),
    "clear": ("clear",),
    "goat": ("goat",),
    "aush": ("aush",),
    "poisonrec": ("hybrid",),
    "random": ("random",),
    "average": ("average",),
    "bandwagon": ("bandwagon",),
    "cheatagent": ("probe", "goat", "hybrid"),
}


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


def _sps_config(config: dict[str, Any], seed: int, **overrides: Any) -> SPSConfig:
    values = {
        key: value
        for key, value in config["defense"].items()
        if key in SPSConfig.__dataclass_fields__
    }
    values.update(overrides)
    values.setdefault("seed", seed)
    return SPSConfig(**values)


@lru_cache(maxsize=8)
def _cached_dataset(root: str, dataset: str, users: int, items: int, density: float, seed: int):
    config = {"data": {"root": root, "users": users, "items": items, "density": density}}
    return load_dataset(config, dataset, seed)


def _dataset(config: dict[str, Any], dataset: str) -> InteractionData:
    data = config["data"]
    return _cached_dataset(
        str(data.get("root", "data/raw")),
        dataset,
        int(data.get("users", 120)),
        int(data.get("items", 80)),
        float(data.get("density", 0.08)),
        int(config["run"]["seed"]),
    )


def headline_cell(config: dict[str, Any]) -> tuple[str, str]:
    """The deep-dive cell (ML-1M, LightGCN) when configured, else the first configured cell."""
    datasets, victims = configured_datasets(config), configured_victims(config)
    return (
        "ml-1m" if "ml-1m" in datasets else datasets[0],
        "lightgcn" if "lightgcn" in victims else victims[0],
    )


def evaluation_targets(config: dict[str, Any], dataset: str) -> list[int]:
    """The reserved evaluation targets of splits.json (App. E), as item indices."""
    data = _dataset(config, dataset)
    reserved = target_splits(dataset, data.matrix, data.item_ids)["evaluation"]
    count = int(config["attack"].get("targets", 5))
    return [data.item_ids.index(item) for item in reserved[:count]]


def _profile_budget(config: dict[str, Any], dataset: str) -> int:
    attack = config["attack"]
    if dataset == "douban":
        return int(attack.get("profile_budget_douban", 50))
    return int(attack.get("profile_budget", attack.get("profile_budget_movielens", 30)))


def _make_defense(
    config: dict[str, Any], name: str, seed: int, overrides: dict[str, Any]
) -> SPSDefense | BaselineDefense | NoDefense:
    fpr_cap = float(config["defense"]["fpr_cap"])
    if name == "sps":
        profile_path = config.get("calibration", {}).get("profile_path")
        profiles = (
            ProfileStore.load(profile_path)
            if profile_path and Path(profile_path).exists()
            else None
        )
        return SPSDefense(_sps_config(config, seed, **overrides), profiles=profiles)
    if name == "none":
        return NoDefense()
    if name == "adaptive-multiview":
        return AdaptiveMultiViewDefense(fpr_cap, seed=seed)
    return BaselineDefense(name, fpr_cap)


def _feedback(
    flags: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
    oracle_f1: float | None,
) -> PlatformFeedback:
    """Platform moderation: each flagged user is audited with probability ``fraction``."""
    flagged = np.flatnonzero(flags)
    audited = flagged[rng.random(len(flagged)) < fraction]
    return PlatformFeedback(audited, labels[audited].astype(bool), oracle_f1)


def _post_defense_hit_rate(
    config: dict[str, Any],
    victim: str,
    seed: int,
    matrix: np.ndarray,
    genuine: int,
    removed: np.ndarray,
    target: int,
) -> float:
    """Remove every user flagged at any round, re-train, and score HR@K on genuine users."""
    model_cfg = config["model"]
    keep = np.ones(len(matrix), dtype=bool)
    keep[removed] = False
    if keep.sum() < 2:
        keep[:] = True
    model = build_recommender(
        victim,
        backend=model_cfg.get("backend", "spectral"),
        embedding_dim=int(model_cfg.get("embedding_dim", 16)),
        epochs=int(model_cfg.get("epochs", 3)),
        learning_rate=float(model_cfg.get("learning_rate", 0.01)),
        seed=seed,
    ).fit(matrix[keep])
    genuine_rows = np.flatnonzero(keep[:genuine])
    top_k = int(config["evaluation"]["top_k"])
    return hit_rate_at_k(model.recommend(top_k)[: len(genuine_rows)], [target], top_k)


def _episode(
    config: dict[str, Any],
    seed: int,
    target: int,
    defense_name: str = "sps",
    *,
    dataset: str | None = None,
    victim: str | None = None,
    attacker_name: str = "agentic",
    knowledge: str | None = None,
    rounds: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One evaluation episode: one (seed, target item) pair over T adaptive rounds."""
    overrides = overrides or {}
    default_dataset, default_victim = headline_cell(config)
    dataset = dataset or default_dataset
    victim = victim or default_victim
    attack_cfg = config["attack"]
    data = _dataset(config, dataset)
    clean = data.matrix
    bridge, decoys = bridge_and_decoys(clean, [target])
    if attacker_name not in ATTACK_ALIASES:
        raise ValueError(f"unknown attacker {attacker_name!r}")
    attacker = AdaptiveShillingAttack(
        _profile_budget(config, dataset),
        int(attack_cfg.get("adapt_every", 10)),
        knowledge or attack_cfg.get("knowledge", "black_box"),
        seed,
        ATTACK_ALIASES[attacker_name],
    )
    defense = _make_defense(config, defense_name, seed, overrides)
    family = build_recommender(victim).family
    metadata = {"pre_episode_users": len(clean)}
    fake_users = int(attack_cfg["fake_users"])
    # Validation snapshot for eta: the clean matrix plus one held-out injected batch.
    held_out = AdaptiveShillingAttack(
        _profile_budget(config, dataset), seed=seed + 1_000_000
    ).generate(clean, [target], max(4, fake_users // 2), 0, decoys, bridge)
    defense.calibrate(
        [
            RoundObservation(
                np.vstack([clean, held_out.profiles]),
                clean,
                np.vstack([data.timestamps, held_out.timestamps]),
                {target},
                bridge,
                decoys,
                0,
                1,
                family,
                metadata=metadata,
            )
        ],
        [np.r_[np.zeros(len(clean), dtype=int), held_out.labels]],
    )
    audit_fraction = float(
        overrides.get("audit_fraction", config["defense"].get("audit_fraction", 0.05))
    )
    oracle = overrides.get("sh_trigger", config["defense"].get("sh_trigger")) == "oracle"
    rng = np.random.default_rng(seed + 7)
    total_rounds = rounds or int(attack_cfg["rounds"])
    previous, previous_validator = clean, 1.0
    removed: set[int] = set()
    records: list[dict[str, Any]] = []
    current = clean
    for round_index in range(1, total_rounds + 1):
        batch = attacker.generate(clean, [target], fake_users, round_index, decoys, bridge)
        current = np.vstack([clean, batch.profiles])
        labels = np.r_[np.zeros(len(clean), dtype=int), batch.labels]
        # Placeholder validator: a pool-mean score that declines linearly over the episode.
        validator = max(0.0, 1.0 - 0.02 * round_index)
        observation = RoundObservation(
            current,
            previous,
            np.vstack([data.timestamps, batch.timestamps]),
            {target},
            bridge,
            decoys,
            round_index,
            total_rounds,
            family,
            validator,
            previous_validator,
            round_index > 1,
            metadata,
        )
        started = time.perf_counter()
        # Ground-truth labels are evaluation-only and never reach the defender.
        output = defense.run_round(observation)
        elapsed_ms = (time.perf_counter() - started) * 1000
        metrics = detection_metrics(labels, output.predictions, output.scores)
        fired = defense.observe_feedback(
            observation,
            _feedback(
                output.predictions, labels, audit_fraction, rng, metrics["f1"] if oracle else None
            ),
        )
        removed.update(np.flatnonzero(output.predictions).tolist())
        attacker.update(
            success=1 - metrics["recall"],
            flagged_rate=float(output.predictions[-len(batch.labels) :].mean()),
            exposed_types=batch.attack_types,
        )
        surrogate = output.metadata.get("surrogate", {})
        proxy = getattr(defense, "proxy_series", [None])
        records.append(
            {
                "seed": seed,
                "target": data.item_ids[target],
                "round": round_index,
                "dataset": dataset,
                "victim": victim,
                "attacker": attacker_name,
                "defense": defense_name,
                "dataset_users": int(clean.shape[0]),
                "dataset_items": int(clean.shape[1]),
                "dataset_interactions": int(clean.sum()),
                "dataset_density_percent": float(100 * clean.mean()),
                "strategy": output.strategy,
                "reference_strategy": dispatch(observation).key,
                "planner_valid": bool(output.metadata.get("planner_valid", True)),
                "selected_skills": output.selected_skills,
                "modeled_cost_ms": output.cost_ms,
                "wall_clock_ms": elapsed_ms,
                **{f"stage_{k}": v for k, v in output.metadata.get("timings", {}).items()},
                "surrogate_monotone": surrogate.get("monotone"),
                "surrogate_greedy": surrogate.get("greedy_value"),
                "surrogate_optimal": surrogate.get("optimal_value"),
                "sh_fired": bool(fired),
                "proxy_f1": proxy[-1] if proxy else None,
                **metrics,
            }
        )
        previous, previous_validator = current, validator
    hit_rate = _post_defense_hit_rate(
        config, victim, seed, current, len(clean), np.asarray(sorted(removed), dtype=int), target
    )
    for record in records:
        record["target_hit_rate"] = hit_rate
    return records


def _cell(config: dict[str, Any], defense_name: str = "sps", **kwargs: Any) -> list[dict[str, Any]]:
    """All evaluation episodes of one cell: configured seeds x reserved target items."""
    dataset = kwargs.get("dataset") or headline_cell(config)[0]
    return [
        row
        for seed in config["run"]["seeds"]
        for target in evaluation_targets(config, dataset)
        for row in _episode(config, int(seed), target, defense_name, **kwargs)
    ]


def _tagged(rows: list[dict[str, Any]], **tags: Any) -> list[dict[str, Any]]:
    for row in rows:
        row.update(tags)
    return rows


def detection_performance(config: dict[str, Any]) -> list[dict[str, Any]]:
    names = config["defense"].get("names", ["fap", "graphrfi", "multiview", "sps"])
    names = list(dict.fromkeys(["none", *names]))
    return [
        row
        for dataset in configured_datasets(config)
        for victim in configured_victims(config)
        for attacker in config["attack"].get("names", ["agentic"])
        for name in names
        for row in _cell(config, name, dataset=dataset, victim=victim, attacker_name=attacker)
    ]


def adaptive_robustness(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Fig. adaptive and Table robustness_whitebox, including the observable-SH block."""
    result = []
    for knowledge in ("black_box", "white_box"):
        for name in ("fap", "graphrfi", "multiview", "adaptive-multiview", "sps"):
            result.extend(_tagged(_cell(config, name, knowledge=knowledge), knowledge=knowledge))
    sh_variants = {
        **{f"audit_{a:g}": {"audit_fraction": a} for a in (0.0, 0.01, 0.05, 0.1)},
        "oracle_trigger": {"sh_trigger": "oracle"},
        "no_sh": {"sh_trigger": "off"},
    }
    for variant, overrides in sh_variants.items():
        rows = _cell(config, "sps", knowledge="black_box", overrides=overrides)
        result.extend(_tagged(rows, knowledge="black_box", sh_variant=variant))
    return result


def cross_cell_robustness(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row
        for dataset in configured_datasets(config)
        for victim in configured_victims(config)
        for row in _cell(config, "sps", dataset=dataset, victim=victim)
    ]


def budget_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    """F1, modeled charge and wall-clock across B up to the 41.6 ms template maximum."""
    result = []
    for budget in (5, 10, 20, 30, 40, 41.6):
        for name in ("multiview", "sps"):
            rows = _cell(config, name, overrides={"budget_ms": float(budget)})
            result.extend(_tagged(rows, budget_ms=budget))
    return result


ABLATIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "full": ("sps", {}),
    "catalog_only": ("multiview", {}),
    "without_strategy": ("sps", {"use_strategies": False}),
    "without_profiles": ("sps", {"use_profiles": False}),
    "without_decay": ("sps", {"use_decay": False}),
    "without_complementarity": ("sps", {"use_complementarity": False}),
    "without_cost": ("sps", {"use_cost": False}),
    "without_honeypot": ("sps", {"include_honeypot": False}),
    "without_sh": ("sps", {"sh_trigger": "off"}),
    "rule_planner": ("sps", {"planner": "deterministic"}),
    "random_strategy": ("sps", {"planner": "random"}),
    "all_skills": ("sps", {"retrieval": "all"}),
    "random_subset": ("sps", {"retrieval": "random"}),
    "best_single": ("sps", {"retrieval": "best_single"}),
}
TIER_ABLATIONS = ("full", "catalog_only", "without_strategy", "without_profiles")
ABLATION_EXTRA_CELLS = (("ml-100k", "gmf"), ("douban", "lightgcn"))


def component_ablation(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for name, (defender, overrides) in ABLATIONS.items():
        result.extend(_tagged(_cell(config, defender, overrides=overrides), variant=name))
    datasets, victims = configured_datasets(config), configured_victims(config)
    for dataset, victim in ABLATION_EXTRA_CELLS:
        if dataset not in datasets or victim not in victims:
            continue
        for name in TIER_ABLATIONS:
            defender, overrides = ABLATIONS[name]
            rows = _cell(config, defender, dataset=dataset, victim=victim, overrides=overrides)
            result.extend(_tagged(rows, variant=name))
    return result


def prompt_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    is_smoke = config["run"].get("mode") == "smoke"
    execution = "deterministic_smoke_control" if is_smoke else "llm"
    planner = {} if is_smoke else {"planner": "llm"}
    for prompt in ("goal_focused", "priority", "calculation", "expert_role"):
        rows = _cell(config, "sps", overrides={"prompt_variant": prompt, **planner})
        result.extend(_tagged(rows, prompt=prompt, trace_style="reflexion", execution=execution))
    for trace_style in ("react", "reflexion"):
        overrides = {"prompt_variant": "calculation", "trace_style": trace_style, **planner}
        rows = _cell(config, "sps", overrides=overrides)
        result.extend(
            _tagged(rows, prompt="calculation", trace_style=trace_style, execution=execution)
        )
    return result


def hyperparameter_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    sweeps = {
        "fpr_cap": (0.01, 0.02, 0.05, 0.10, 0.20),
        "profile_budget": (10, 30, 50, 100),
        "fake_users": (10, 50, 100, 500),
        "calibration_runs": (1000, 5000, 20000, 100000),
    }
    result = []
    is_smoke = config["run"].get("mode") == "smoke"
    for parameter, values in sweeps.items():
        for value in values:
            variant = deepcopy(config)
            if parameter == "fpr_cap":
                variant["defense"]["fpr_cap"] = value
            elif parameter in {"profile_budget", "fake_users"}:
                variant["attack"][parameter] = value
            else:
                variant.setdefault("calibration", {})["runs"] = value
                if not is_smoke:
                    paths = variant["calibration"].get("profile_paths_by_runs", {})
                    profile_path = paths.get(str(value), paths.get(value))
                    if not profile_path or not Path(profile_path).exists():
                        raise FileNotFoundError(
                            "calibration-size sensitivity requires a separately fitted profile "
                            f"for {value} runs; configure calibration.profile_paths_by_runs"
                        )
                    variant["calibration"]["profile_path"] = profile_path
            execution = (
                "deterministic_smoke_control"
                if is_smoke and parameter == "calibration_runs"
                else "measured"
            )
            result.extend(
                _tagged(
                    _cell(variant, "sps"), parameter=parameter, value=value, execution=execution
                )
            )
    return result


TRIGGER_THRESHOLDS = (
    "bridge_threshold",
    "focal_threshold",
    "validator_threshold",
    "drift_threshold",
)
TRIGGER_ATTACKS = ("aush", "goat", "clear", "agent4sr", "agentic")


def trigger_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Table trigger_sensitivity: each threshold scaled 0.5-2x across five attacks.

    Thresholds define the reference rule, so the sweep runs the first-match planner.
    """
    defaults = SPSConfig()
    result = []
    for name in TRIGGER_THRESHOLDS:
        base = float(config["defense"].get(name, getattr(defaults, name)))
        for factor in (0.5, 1.0, 2.0):
            overrides = {name: base * factor, "planner": "deterministic"}
            for attacker in TRIGGER_ATTACKS:
                rows = _cell(config, "sps", attacker_name=attacker, overrides=overrides)
                result.extend(_tagged(rows, threshold=name, factor=factor))
    return result


def profile_heatmaps(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Profile fields: theta_auc(x) by target-popularity quartile and Sigma.

    With a calibrated profile file the fields are read from it (the paper figures);
    otherwise they are measured on the headline dataset with one batch per
    attack type and quartile.
    """
    catalog = SkillCatalog()
    keys = list(catalog)
    rows: list[dict[str, Any]] = []
    profile_path = config.get("calibration", {}).get("profile_path")
    if profile_path and Path(profile_path).exists():
        store = ProfileStore.load(profile_path)
        history = np.asarray(store.profiles[keys[0]].history_x)
        center = np.median(history, axis=0) if len(history) else np.zeros(5)
        for quartile in range(1, 5):
            vector = center.copy()
            vector[0] = (quartile - 1) / 3
            for key in keys:
                value = store.profiles[key].predicted_auc(Regime.from_vector(vector))
                rows.append(
                    {"kind": "reliability", "skill": key, "quartile": quartile, "value": value}
                )
        correlation = store.complementarity
        source = "calibrated_profile"
    else:
        dataset, victim = headline_cell(config)
        data = _dataset(config, dataset)
        clean = data.matrix
        score_blocks: list[np.ndarray] = []
        quartile_of = item_quartiles(clean)
        calibration_targets = [
            data.item_ids.index(item)
            for item in target_splits(dataset, clean, data.item_ids)["calibration"]
        ]
        for quartile in range(1, 5):
            auc_values = {key: [] for key in keys}
            pool = [i for i in calibration_targets if quartile_of[i] == quartile] or [
                i for i in range(clean.shape[1]) if quartile_of[i] == quartile
            ]
            for offset, attack_type in enumerate(ATTACK_TYPES):
                seed = int(config["run"]["seed"]) + quartile * 100 + offset
                target = int(np.random.default_rng(seed).choice(pool))
                bridge, decoys = bridge_and_decoys(clean, [target])
                attacker = AdaptiveShillingAttack(
                    _profile_budget(config, dataset), seed=seed, allowed_types=(attack_type,)
                )
                batch = attacker.generate(
                    clean, [target], int(config["attack"].get("fake_users", 12)), 1, decoys, bridge
                )
                observation = RoundObservation(
                    np.vstack([clean, batch.profiles]),
                    clean,
                    np.vstack([data.timestamps, batch.timestamps]),
                    {target},
                    bridge,
                    decoys,
                    1,
                    1,
                    build_recommender(victim).family,
                )
                labels = np.r_[np.zeros(len(clean), dtype=int), batch.labels]
                scores = catalog.score_all(observation)
                score_blocks.append(np.stack([scores[key] for key in keys], axis=1))
                for key, values in scores.items():
                    auc_values[key].append(float(roc_auc_score(labels, values)))
            for key in keys:
                rows.append(
                    {
                        "kind": "reliability",
                        "skill": key,
                        "quartile": quartile,
                        "value": float(np.mean(auc_values[key])),
                    }
                )
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.nan_to_num(np.corrcoef(np.vstack(score_blocks), rowvar=False))
        np.fill_diagonal(correlation, 1.0)
        source = "measured"
    for left_index, left in enumerate(keys):
        for right_index, right in enumerate(keys):
            rows.append(
                {
                    "kind": "complementarity",
                    "skill": left,
                    "other_skill": right,
                    "value": float(correlation[left_index, right_index]),
                }
            )
    return _tagged(rows, source=source)


def strategy_adaptivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    """RQ5: reference-rule agreement, invalid-output rate, and F1 against the rule planner."""
    is_smoke = config["run"].get("mode") == "smoke"
    planner = config["defense"].get("planner", "deterministic")
    result = _tagged(
        _cell(config, "sps"),
        planner=planner,
        execution="deterministic_smoke_control" if is_smoke and planner == "llm" else "measured",
    )
    if planner != "deterministic":
        rows = _cell(config, "sps", overrides={"planner": "deterministic"})
        result.extend(_tagged(rows, planner="deterministic", execution="measured"))
    return result


def backbone_sensitivity(config: dict[str, Any]) -> list[dict[str, Any]]:
    backbones = [
        "qwen2.5-32b",
        "qwen2.5-7b",
        "llama-3.1-70b",
        "llama-3.1-8b",
        "mistral-large",
        "gpt-4o-mini",
    ]
    rows = []
    is_smoke = config["run"].get("mode") == "smoke"
    for backbone in backbones:
        for mode, defender in (("prompt_only", "semanticshield"), ("full", "sps")):
            overrides = {} if is_smoke else {"planner": "llm", "llm_model": backbone}
            results = _cell(config, defender, overrides=overrides)
            rows.append(
                {
                    "backbone": backbone,
                    "mode": mode,
                    "f1": float(np.mean([row["f1"] for row in results])),
                    "execution": "deterministic_smoke_control" if is_smoke else "llm",
                }
            )
    return rows


def simulator_transfer(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Frozen-profile simulator transfer and leave-one-out calibration-source transfer."""
    rows = []
    for simulator, attacker in (
        ("in_domain", "agentic"),
        ("agent4sr", "agent4sr"),
        ("cheatagent", "cheatagent"),
    ):
        rows.extend(_tagged(_cell(config, "sps", attacker_name=attacker), simulator=simulator))
    held_out = config.get("calibration", {}).get("profile_paths_loo", {})
    for factor, path in held_out.items():
        kind, value = factor.split("=", 1)
        if not Path(path).exists():
            raise FileNotFoundError(f"leave-one-out profile for {factor} not found: {path}")
        variant = deepcopy(config)
        variant["calibration"]["profile_path"] = path
        cell = {
            "attack": {"attacker_name": value},
            "victim": {"victim": value},
            "dataset": {"dataset": value},
        }[kind]
        rows.extend(_tagged(_cell(variant, "sps", **cell), simulator=f"loo_{factor}"))
    return rows


def knowledge_lifecycle(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for host in ("fap", "graphrfi", "multiview"):
        variants = [
            ("vanilla", host, {}),
            ("skills", "multiview", {}),
            ("skill_profile", "sps", {"use_strategies": False}),
            ("strategy", "sps", {"use_profiles": False}),
            ("all", "sps", {}),
        ]
        for component, defender, overrides in variants:
            rows = _cell(config, defender, overrides=overrides)
            result.extend(_tagged(rows, host=host, component=component))
    return result


def compute_breakdown(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-stage wall-clock and modeled charge on the headline cell.

    Includes uniform loading (common reliability, no cost or redundancy terms) and
    TDA-only dispatch next to the full system.
    """
    names = config["defense"].get("names", ["fap", "graphrfi", "multiview", "sps"])
    result = []
    for name in dict.fromkeys(names):
        result.extend(_tagged(_cell(config, name), variant=name))
    uniform = {"use_profiles": False, "use_cost": False, "use_complementarity": False}
    result.extend(_tagged(_cell(config, "sps", overrides=uniform), variant="uniform_loading"))
    tda_only = {"use_strategies": False}
    result.extend(_tagged(_cell(config, "sps", overrides=tda_only), variant="tda_only"))
    return result


EXPERIMENTS: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {
    "detection-performance": detection_performance,
    "adaptive-robustness": adaptive_robustness,
    "cross-cell-robustness": cross_cell_robustness,
    "component-ablation": component_ablation,
    "prompt-sensitivity": prompt_sensitivity,
    "hyperparameter-sensitivity": hyperparameter_sensitivity,
    "trigger-sensitivity": trigger_sensitivity,
    "budget-sensitivity": budget_sensitivity,
    "profile-heatmaps": profile_heatmaps,
    "strategy-adaptivity": strategy_adaptivity,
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
