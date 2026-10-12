from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from sps.defense.skills import SkillCatalog
from sps.defense.strategies import ROLE_COSTS_MS, ROLE_FAMILIES, ROLE_NAMES
from sps.metrics import paired_bootstrap
from sps.types import Role

PAPER_FIGURES = {
    "fig_adaptive.png",
    "fig_budget.png",
    "fig_complementarity_matrix.png",
    "fig_llm_backbone.png",
    "fig_reliability_heatmap.png",
    "fig_intro_demand_v3.png",
    "fig_overview3.png",
}

PAPER_TABLES = {
    "tab_ablation.tex",
    "tab_compute_breakdown.tex",
    "tab_coverage_rationale.tex",
    "tab_cross_victim.tex",
    "tab_datasets.tex",
    "tab_hr_drop.tex",
    "tab_hyperparam_sensitivity.tex",
    "tab_main_results.tex",
    "tab_notation.tex",
    "tab_novelty.tex",
    "tab_prompt_engineering.tex",
    "tab_prompt_sensitivity.tex",
    "tab_reusability.tex",
    "tab_robustness_crosscell.tex",
    "tab_robustness_whitebox.tex",
    "tab_roles.tex",
    "tab_sensitivity_combined.tex",
    "tab_simulator_transfer.tex",
    "tab_skill_catalogue.tex",
    "tab_trigger_sensitivity.tex",
    "tab_strategy_adaptivity.tex",
    "tab_fpr.tex",
    "tab_perseed.tex",
    "tab_paired_bootstrap.tex",
    "tab_surrogate_diagnostics.tex",
}

EPISODE = ["dataset", "victim", "attacker", "seed", "target"]


def _read_records(root: Path, name: str) -> pd.DataFrame:
    path = root / name / "records.json"
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))


def _save_table(frame: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    path.write_text(
        frame.to_latex(index=False, float_format="%.3f", caption=caption, label=label, escape=True),
        encoding="utf-8",
    )


def _alias(source: Path, destination: Path, written: list[Path]) -> None:
    if source.exists():
        shutil.copyfile(source, destination)
        written.append(destination)


def _write_method_tables(tables: Path, written: list[Path]) -> None:
    catalog = SkillCatalog()
    skill_rows = []
    for key in catalog:
        skill = catalog[key]
        safety, completeness, executability, maintainability, cost_awareness = catalog.cards[key]
        skill_rows.append(
            {
                "ID": key,
                "Skill": skill.name,
                "Family": skill.family,
                "Safety": safety,
                "Completeness": completeness,
                "Executability": executability,
                "Maintainability": maintainability,
                "Cost-awareness": cost_awareness,
                "ms": skill.cost_ms,
            }
        )
    path = tables / "tab_skill_catalogue.tex"
    _save_table(
        pd.DataFrame(skill_rows),
        path,
        "The twelve atomic SPS detection skills.",
        "tab:skill_catalogue",
    )
    written.append(path)

    role_rows = []
    for role, name in ROLE_NAMES.items():
        skills = ", ".join(sorted(ROLE_FAMILIES[role], key=lambda key: int(key[1:]))) or "--"
        if role == Role.TRUST_UPDATER:
            skills, cost = "label propagation, trust update", "not charged"
        else:
            cost = f"{ROLE_COSTS_MS[role]:g}"
        role_rows.append({"Role": name, "Code": role.value, "Skills": skills, "Charge (ms)": cost})
    path = tables / "tab_roles.tex"
    _save_table(
        pd.DataFrame(role_rows), path, "Role skill families and family charge.", "tab:roles"
    )
    written.append(path)

    notation = [
        ("U, I, M, N", "User/item sets and their sizes"),
        ("R, R'_t, delta R_t", "Clean, poisoned, and new interaction matrices"),
        ("M_a, L, T, t", "Fake users, profile budget, horizon, and round"),
        ("K, k, c_k, s_k", "Skill catalog, skill, cost, and suspicion score"),
        ("B, alpha", "Per-round labor budget and FPR cap"),
        ("tau, z_hat, z", "Trust, predicted label, and true label"),
        ("theta_auc, rho, Sigma", "Reliability, decay, and complementarity"),
    ]
    path = tables / "tab_notation.tex"
    _save_table(
        pd.DataFrame(notation, columns=["Symbol", "Description"]),
        path,
        "Summary of key notation.",
        "tab:notation",
    )
    written.append(path)

    novelty = pd.DataFrame(
        [
            ("FAP", False, False, False, False, False),
            ("RDMA", False, False, False, False, False),
            ("GraphRfi", False, False, False, False, False),
            ("DHAGCN", "partial", False, False, False, False),
            ("SemanticShield", False, False, False, False, True),
            ("LLM-MAD", "partial", False, False, False, True),
            ("MultiView", True, False, False, False, False),
            ("SPS", True, True, True, True, True),
        ],
        columns=[
            "Method",
            "Multi-detector",
            "Self-reliability",
            "Composition",
            "Cost-aware",
            "Agentic LLM",
        ],
    )
    path = tables / "tab_novelty.tex"
    _save_table(novelty, path, "Method-functional comparison.", "tab:novelty")
    written.append(path)


def _line(
    frame: pd.DataFrame, x: str, y: str, hue: str, path: Path, xlabel: str, ylabel: str
) -> None:
    plt.figure(figsize=(6.2, 3.8))
    sns.lineplot(data=frame, x=x, y=y, hue=hue, marker="o", errorbar=None)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def _box(axis, x: float, y: float, width: float, height: float, text: str, color: str) -> None:
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.02",
            facecolor=color,
            edgecolor="#263238",
            linewidth=1.2,
        )
    )
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)


def _write_conceptual_figures(figures: Path, written: list[Path]) -> None:
    figure, axis = plt.subplots(figsize=(10, 3.2))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 3)
    axis.axis("off")
    phases = [
        (0.3, "Reconnaissance\nbridge probes", "#dbeafe"),
        (2.7, "Warm-up\nprofile building", "#e0f2fe"),
        (5.1, "Promotion volley\ncoordinated push", "#fee2e2"),
        (7.5, "Stealth reset\ncleanup and drift", "#fef3c7"),
    ]
    for index, (x, text, color) in enumerate(phases):
        _box(axis, x, 1.25, 1.9, 0.8, text, color)
        if index < len(phases) - 1:
            axis.add_patch(
                FancyArrowPatch(
                    (x + 1.9, 1.65),
                    (phases[index + 1][0], 1.65),
                    arrowstyle="->",
                    mutation_scale=14,
                )
            )
    axis.text(
        5,
        2.55,
        "Adaptive shilling episode: evidence changes across phases",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    axis.text(
        5,
        0.55,
        "Profile  •  Group  •  Sequence  •  Embedding/active evidence",
        ha="center",
        fontsize=10,
    )
    path = figures / "fig_intro_demand_v3.png"
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)
    written.append(path)

    figure, axis = plt.subplots(figsize=(10, 4.8))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 5)
    axis.axis("off")
    modules = ["Detector Profile", "Memory", "Planning", "Implementation"]
    for index, module in enumerate(modules):
        x = 0.35 + index * 2.45
        _box(axis, x, 3.25, 1.9, 0.75, module, "#dbeafe")
        if index < len(modules) - 1:
            axis.add_patch(
                FancyArrowPatch(
                    (x + 1.9, 3.62), (x + 2.45, 3.62), arrowstyle="->", mutation_scale=14
                )
            )
    tiers = [
        ("Skills", "12 atomic detectors"),
        ("Skill Profiles", "reliability • decay • complementarity"),
        ("Strategies", "phase-conditioned role dispatch"),
    ]
    for index, (title, subtitle) in enumerate(tiers):
        _box(axis, 0.8 + index * 3.05, 1.55, 2.5, 0.8, f"{title}\n{subtitle}", "#dcfce7")
    axis.text(
        5,
        4.55,
        "SPS runtime and three-tier knowledge stack",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    axis.text(
        5, 0.65, "PA  •  GI  •  SA  •  HO  •  TU  •  RS defender roles", ha="center", fontsize=10
    )
    path = figures / "fig_overview3.png"
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)
    written.append(path)


def _endpoints(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Mean F1 at the first and the last round of every group, and their difference."""
    first = frame[frame["round"] == frame["round"].min()].groupby(groups)["f1"].mean()
    last = frame[frame["round"] == frame["round"].max()].groupby(groups)["f1"].mean()
    result = pd.DataFrame({"start": first, "end": last}).reset_index()
    result["delta"] = result["end"] - result["start"]
    return result


def _proxy_correlation(frame: pd.DataFrame) -> float:
    """Correlation between the windowed proxy F1 and true per-round F1, pooled over rounds."""
    usable = frame.dropna(subset=["proxy_f1"])
    if len(usable) < 3 or usable["proxy_f1"].nunique() < 2 or usable["f1"].nunique() < 2:
        return float("nan")
    return float(usable["proxy_f1"].astype(float).corr(usable["f1"].astype(float)))


def _write_statistics(detection: pd.DataFrame, tables: Path, written: list[Path]) -> None:
    """Per-seed results, paired bootstrap against MultiView, and App. D diagnostics."""
    if not set(EPISODE).issubset(detection.columns):
        return
    episodes = detection.groupby([*EPISODE, "defense"], as_index=False)["f1"].mean()
    perseed = (
        episodes[episodes["defense"].isin(["sps", "multiview"])]
        .groupby(["dataset", "victim", "attacker", "defense", "seed"], as_index=False)["f1"]
        .mean()
        .pivot(index=["dataset", "victim", "attacker", "defense"], columns="seed", values="f1")
        .reset_index()
    )
    path = tables / "tab_perseed.tex"
    _save_table(perseed, path, "Per-seed F1, mean over target items.", "tab:perseed")
    written.append(path)

    rows = []
    wide = episodes.pivot(index=EPISODE, columns="defense", values="f1").reset_index()
    if {"sps", "multiview"}.issubset(wide.columns):
        for (dataset, attacker), group in wide.groupby(["dataset", "attacker"]):
            stats = paired_bootstrap(group["sps"].tolist(), group["multiview"].tolist())
            rows.append({"dataset": dataset, "attacker": attacker, **stats})
    path = tables / "tab_paired_bootstrap.tex"
    _save_table(
        pd.DataFrame(rows, columns=["dataset", "attacker", "diff", "low", "high", "p"]),
        path,
        "SPS minus MultiView F1: paired episode bootstrap (10,000 resamples).",
        "tab:paired_bootstrap",
    )
    written.append(path)

    sps = detection[detection["defense"] == "sps"].dropna(subset=["surrogate_optimal"])
    diagnostics = pd.DataFrame(
        [
            {
                "rounds": len(sps),
                "monotone_fraction": float(sps["surrogate_monotone"].astype(bool).mean())
                if len(sps)
                else float("nan"),
                "greedy_to_optimal": float(
                    (sps["surrogate_greedy"] / sps["surrogate_optimal"])[
                        sps["surrogate_optimal"] > 0
                    ].mean()
                )
                if len(sps)
                else float("nan"),
            }
        ]
    )
    path = tables / "tab_surrogate_diagnostics.tex"
    _save_table(
        diagnostics,
        path,
        "Surrogate diagnostics: share of monotone rounds and greedy-to-optimal ratio of g_t.",
        "tab:surrogate_diagnostics",
    )
    written.append(path)


def build_report(results_dir: str | Path, output_dir: str | Path) -> list[Path]:
    """Build every available publication artifact from raw records."""
    results, output = Path(results_dir), Path(output_dir)
    figures, tables = output / "figures", output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    detection = _read_records(results, "detection-performance")
    if not detection.empty:
        dataset_summary = detection.groupby("dataset", as_index=False).agg(
            users=("dataset_users", "first"),
            items=("dataset_items", "first"),
            interactions=("dataset_interactions", "first"),
            density_percent=("dataset_density_percent", "first"),
        )
        dataset_path = tables / "tab_datasets.tex"
        _save_table(
            dataset_summary, dataset_path, "Datasets used in the evaluation.", "tab:datasets"
        )
        written.append(dataset_path)
        summary = detection.groupby("defense", as_index=False).agg(
            f1=("f1", "mean"),
            fpr=("fpr", "mean"),
            hit_rate=("target_hit_rate", "mean"),
            modeled_cost_ms=("modeled_cost_ms", "mean"),
            wall_clock_ms=("wall_clock_ms", "mean"),
        )
        path = tables / "detection_performance.tex"
        _save_table(
            summary[["defense", "f1", "fpr", "hit_rate"]],
            path,
            "Detection and downstream recommendation performance.",
            "tab:detection_performance",
        )
        written.append(path)
        fpr = detection[detection["defense"] != "none"].groupby("defense")["fpr"].mean()
        path = tables / "tab_fpr.tex"
        _save_table(
            fpr.to_frame().T.reset_index(drop=True),
            path,
            "Realized FPR on evaluation episodes (cap alpha).",
            "tab:fpr",
        )
        written.append(path)
        _write_statistics(detection, tables, written)
        grouped_artifacts = [
            (
                ["dataset", "attacker", "defense"],
                "main_results.tex",
                "Main detection results.",
                "tab:main_results",
                ["f1", "fpr"],
            ),
            (
                ["victim", "defense"],
                "cross_victim.tex",
                "Cross-victim detection results.",
                "tab:cross_victim",
                ["f1"],
            ),
            (
                ["dataset", "defense"],
                "downstream_impact.tex",
                "Post-defense target hit rate.",
                "tab:downstream_impact",
                ["target_hit_rate"],
            ),
        ]
        for groups, filename, caption, label, values in grouped_artifacts:
            available = [column for column in groups if column in detection]
            if len(available) == len(groups):
                frame = detection.groupby(groups, as_index=False)[values].mean()
                path = tables / filename
                _save_table(frame, path, caption, label)
                written.append(path)

        coverage = detection[(detection["defense"] == "sps") & (detection["attacker"] == "agentic")]
        if not coverage.empty:
            coverage = coverage.groupby(["dataset", "victim"], as_index=False)["f1"].mean()
            coverage = coverage.pivot(index="dataset", columns="victim", values="f1").reset_index()
            path = tables / "tab_coverage_rationale.tex"
            _save_table(
                coverage,
                path,
                "Cross-cell SPS F1 against the agentic attacker.",
                "tab:coverage_rationale",
            )
            written.append(path)

        hr = detection.groupby(["dataset", "defense"], as_index=False)["target_hit_rate"].mean()
        no_defense = hr[hr["defense"] == "none"][["dataset", "target_hit_rate"]].rename(
            columns={"target_hit_rate": "no_defense_hit_rate"}
        )
        hr = hr.merge(no_defense, on="dataset", how="left")
        hr["relative_drop"] = (hr["target_hit_rate"] - hr["no_defense_hit_rate"]) / hr[
            "no_defense_hit_rate"
        ].replace(0, pd.NA)
        path = tables / "tab_hr_drop.tex"
        _save_table(
            hr, path, "Post-defense target-item hit rate and relative change.", "tab:hr_drop"
        )
        written.append(path)

    adaptive = _read_records(results, "adaptive-robustness")
    if not adaptive.empty:
        if "sh_variant" not in adaptive:
            adaptive["sh_variant"] = pd.NA
        main = adaptive[adaptive["sh_variant"].isna()].copy()
        path = figures / "adaptive_robustness.png"
        main["series"] = main["defense"] + " / " + main["knowledge"]
        _line(main, "round", "f1", "series", path, "Adaptive round", "Detection F1")
        written.append(path)
        summary = _endpoints(main, ["defense", "knowledge"])
        table = tables / "adaptive_robustness.tex"
        _save_table(
            summary,
            table,
            "Black-box and white-box adaptive robustness.",
            "tab:adaptive_robustness",
        )
        written.append(table)
        whitebox = summary.pivot(index="defense", columns="knowledge", values="end").reset_index()
        if {"black_box", "white_box"}.issubset(whitebox.columns):
            whitebox["delta"] = whitebox["white_box"] - whitebox["black_box"]
        observable = adaptive[adaptive["sh_variant"].notna()]
        if not observable.empty:
            block = _endpoints(observable, ["sh_variant"]).rename(columns={"end": "black_box"})
            block["firings"] = (
                (
                    observable.groupby(["sh_variant", *EPISODE])["sh_fired"]
                    .sum()
                    .groupby("sh_variant")
                    .mean()
                )
                .reindex(block["sh_variant"])
                .to_numpy()
            )
            block["proxy_true_corr"] = [
                _proxy_correlation(observable[observable["sh_variant"] == variant])
                for variant in block["sh_variant"]
            ]
            block = block.rename(columns={"sh_variant": "defense"})[
                ["defense", "black_box", "firings", "proxy_true_corr"]
            ]
            whitebox = pd.concat([whitebox, block], ignore_index=True, sort=False)
        path = tables / "tab_robustness_whitebox.tex"
        _save_table(
            whitebox,
            path,
            "Black-box versus white-box adaptive robustness.",
            "tab:robustness_whitebox",
        )
        written.append(path)

    budget = _read_records(results, "budget-sensitivity")
    if not budget.empty:
        averaged = budget.groupby(["budget_ms", "defense"], as_index=False)[
            ["f1", "modeled_cost_ms", "wall_clock_ms"]
        ].mean()
        path = figures / "budget_sensitivity.png"
        _line(averaged, "budget_ms", "f1", "defense", path, "Labor budget (ms)", "Detection F1")
        written.append(path)
        path = tables / "budget_sensitivity.tex"
        _save_table(
            averaged,
            path,
            "F1, modeled charge, and measured wall-clock by labor budget.",
            "tab:budget_sensitivity",
        )
        written.append(path)

    compute = _read_records(results, "compute-breakdown")
    if not compute.empty:
        stages = [column for column in compute if column.startswith("stage_")]
        summary = compute.groupby("variant", as_index=False)[
            ["modeled_cost_ms", "wall_clock_ms", *stages]
        ].mean()
        path = tables / "compute_breakdown.tex"
        _save_table(
            summary,
            path,
            "Per-stage wall-clock (ms) and modeled labor charge per round.",
            "tab:compute_breakdown",
        )
        written.append(path)

    ablation = _read_records(results, "component-ablation")
    if not ablation.empty:
        summary = (
            ablation.groupby(["dataset", "victim", "variant"], as_index=False)["f1"]
            .mean()
            .sort_values(["dataset", "victim", "f1"], ascending=[True, True, False])
        )
        path = tables / "component_ablation.tex"
        _save_table(summary, path, "SPS component ablation.", "tab:component_ablation")
        written.append(path)

    cross_cell = _read_records(results, "cross-cell-robustness")
    if not cross_cell.empty:
        endpoints = _endpoints(cross_cell, ["dataset", "victim"])
        path = tables / "cross_cell_robustness.tex"
        _save_table(
            endpoints,
            path,
            "Adaptive robustness across dataset--victim cells.",
            "tab:cross_cell_robustness",
        )
        written.append(path)

    for experiment, group, filename, caption in [
        (
            "prompt-sensitivity",
            ["prompt", "trace_style"],
            "prompt_sensitivity.tex",
            "Prompt and trace-style sensitivity.",
        ),
        (
            "hyperparameter-sensitivity",
            ["parameter", "value"],
            "hyperparameter_sensitivity.tex",
            "Hyperparameter sensitivity.",
        ),
    ]:
        frame = _read_records(results, experiment)
        if not frame.empty:
            summary = frame.groupby(group, as_index=False)["f1"].mean()
            path = tables / filename
            _save_table(summary, path, caption, f"tab:{experiment.replace('-', '_')}")
            written.append(path)

    profiles = _read_records(results, "profile-heatmaps")
    if not profiles.empty:
        reliability = profiles[profiles["kind"] == "reliability"].pivot(
            index="skill", columns="quartile", values="value"
        )
        complementarity = profiles[profiles["kind"] == "complementarity"].pivot(
            index="skill", columns="other_skill", values="value"
        )
        order = [key for key in SkillCatalog() if key in reliability.index]
        reliability = reliability.reindex(order).rename(columns=int)
        complementarity = complementarity.reindex(index=order, columns=order)
        for frame, filename, title, scale, xlabel in [
            (
                reliability,
                "reliability_heatmap.png",
                "Regime-conditional reliability",
                {"vmin": 0, "vmax": 1, "cmap": "viridis", "label": "Detection ROC-AUC"},
                "Target popularity quartile",
            ),
            (
                complementarity,
                "complementarity_matrix.png",
                "Skill complementarity (score correlation)",
                {
                    "vmin": -1,
                    "vmax": 1,
                    "cmap": "RdBu_r",
                    "label": "Pearson correlation of suspicion scores\n"
                    "(lower = more complementary)",
                },
                "Skill",
            ),
        ]:
            plt.figure(figsize=(7, 5))
            sns.heatmap(
                frame,
                vmin=scale["vmin"],
                vmax=scale["vmax"],
                cmap=scale["cmap"],
                annot=True,
                fmt=".2f",
                annot_kws={"fontsize": 10 if frame.shape[1] <= 4 else 7},
                cbar_kws={"label": scale["label"]},
            )
            plt.title(title)
            plt.xlabel(xlabel)
            plt.ylabel("Skill")
            plt.tight_layout()
            path = figures / filename
            plt.savefig(path, dpi=300)
            plt.close()
            written.append(path)

    sensitivity_frames = []
    prompt = _read_records(results, "prompt-sensitivity")
    if not prompt.empty:
        block = prompt.groupby(["prompt", "trace_style"], as_index=False)["f1"].mean()
        block.insert(0, "block", "prompt")
        sensitivity_frames.append(block.astype(object))
    hyper = _read_records(results, "hyperparameter-sensitivity")
    if not hyper.empty:
        block = hyper.groupby(["parameter", "value"], as_index=False)["f1"].mean()
        block.insert(0, "block", "hyperparameter")
        sensitivity_frames.append(block.astype(object))
    transfer = _read_records(results, "simulator-transfer")
    if not transfer.empty:
        block = transfer.groupby("simulator", as_index=False)["f1"].mean()
        block.insert(0, "block", "simulator")
        sensitivity_frames.append(block.astype(object))
    if sensitivity_frames:
        combined = pd.concat(sensitivity_frames, ignore_index=True, sort=False).fillna("--")
        path = tables / "tab_sensitivity_combined.tex"
        _save_table(
            combined,
            path,
            "Combined prompt, hyperparameter, and transfer sensitivity.",
            "tab:sensitivity_combined",
        )
        written.append(path)

    triggers = _read_records(results, "trigger-sensitivity")
    if not triggers.empty:
        cells = triggers.groupby(["threshold", "attacker", "factor"], as_index=False)["f1"].mean()
        summary = cells.groupby(["threshold", "attacker"], as_index=False)["f1"].agg(
            low="min", high="max"
        )
        default = cells[cells["factor"] == 1.0][["threshold", "attacker", "f1"]]
        summary = summary.merge(default.rename(columns={"f1": "default"}), how="left")
        summary["range"] = summary["high"] - summary["low"]
        path = tables / "tab_trigger_sensitivity.tex"
        _save_table(
            summary,
            path,
            "F1 range when each trigger threshold is scaled 0.5--2x.",
            "tab:trigger_sensitivity",
        )
        written.append(path)

    adaptivity = _read_records(results, "strategy-adaptivity")
    if not adaptivity.empty:
        adaptivity["agreement"] = adaptivity["strategy"] == adaptivity["reference_strategy"]
        adaptivity["invalid"] = ~adaptivity["planner_valid"].astype(bool)
        adaptivity["tda"] = adaptivity["strategy"] == "trust_decay_audit"
        summary = adaptivity.groupby("planner", as_index=False)[
            ["agreement", "invalid", "tda", "f1"]
        ].mean()
        path = tables / "tab_strategy_adaptivity.tex"
        _save_table(
            summary,
            path,
            "Reference-rule agreement, invalid-output rate, TDA share, and F1 by planner.",
            "tab:strategy_adaptivity",
        )
        written.append(path)

    backbone = _read_records(results, "backbone-sensitivity")
    if not backbone.empty:
        plt.figure(figsize=(8, 4))
        sns.barplot(data=backbone, x="backbone", y="f1", hue="mode")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        path = figures / "backbone_sensitivity.png"
        plt.savefig(path, dpi=300)
        plt.close()
        written.append(path)

    for experiment, filename, group in [
        ("simulator-transfer", "simulator_transfer.tex", ["simulator"]),
        ("knowledge-lifecycle", "knowledge_lifecycle.tex", ["host", "component"]),
    ]:
        frame = _read_records(results, experiment)
        if not frame.empty:
            frame["tda_fallback"] = frame["strategy"] == "trust_decay_audit"
            summary = frame.groupby(group, as_index=False)[["f1", "tda_fallback"]].mean()
            path = tables / filename
            _save_table(
                summary,
                path,
                experiment.replace("-", " ").title(),
                f"tab:{experiment.replace('-', '_')}",
            )
            written.append(path)
    _write_method_tables(tables, written)
    _write_conceptual_figures(figures, written)

    alias_pairs = [
        (figures / "adaptive_robustness.png", figures / "fig_adaptive.png"),
        (figures / "budget_sensitivity.png", figures / "fig_budget.png"),
        (figures / "reliability_heatmap.png", figures / "fig_reliability_heatmap.png"),
        (figures / "complementarity_matrix.png", figures / "fig_complementarity_matrix.png"),
        (figures / "backbone_sensitivity.png", figures / "fig_llm_backbone.png"),
        (tables / "component_ablation.tex", tables / "tab_ablation.tex"),
        (tables / "compute_breakdown.tex", tables / "tab_compute_breakdown.tex"),
        (tables / "cross_victim.tex", tables / "tab_cross_victim.tex"),
        (tables / "main_results.tex", tables / "tab_main_results.tex"),
        (tables / "hyperparameter_sensitivity.tex", tables / "tab_hyperparam_sensitivity.tex"),
        (tables / "prompt_sensitivity.tex", tables / "tab_prompt_sensitivity.tex"),
        (tables / "prompt_sensitivity.tex", tables / "tab_prompt_engineering.tex"),
        (tables / "cross_cell_robustness.tex", tables / "tab_robustness_crosscell.tex"),
        (tables / "simulator_transfer.tex", tables / "tab_simulator_transfer.tex"),
        (tables / "knowledge_lifecycle.tex", tables / "tab_reusability.tex"),
    ]
    for source, destination in alias_pairs:
        _alias(source, destination, written)
    return written
