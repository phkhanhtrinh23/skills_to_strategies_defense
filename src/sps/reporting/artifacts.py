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

PAPER_FIGURES = {
    "fig_adaptive.png",
    "fig_budget.png",
    "fig_complementarity_matrix.png",
    "fig_llm_backbone.png",
    "fig_reliability_heatmap.png",
    "fig_typemix_recovery.png",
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
}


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
        role_rows.append(
            {"Role": name, "Code": role.value, "Skills": skills, "Cost (ms)": ROLE_COSTS_MS[role]}
        )
    path = tables / "tab_roles.tex"
    _save_table(pd.DataFrame(role_rows), path, "The six SPS defender roles.", "tab:roles")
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
        for filename, columns, caption, label in [
            (
                "detection_performance.tex",
                ["defense", "f1", "fpr", "hit_rate"],
                "Detection and downstream recommendation performance.",
                "tab:detection_performance",
            ),
            (
                "compute_breakdown.tex",
                ["defense", "modeled_cost_ms", "wall_clock_ms"],
                "Modeled and measured per-round compute.",
                "tab:compute_breakdown",
            ),
        ]:
            path = tables / filename
            _save_table(summary[columns], path, caption, label)
            written.append(path)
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
        path = figures / "adaptive_robustness.png"
        adaptive["series"] = adaptive["defense"] + " / " + adaptive["knowledge"]
        _line(adaptive, "round", "f1", "series", path, "Adaptive round", "Detection F1")
        written.append(path)
        summary = (
            adaptive.groupby(["defense", "knowledge"], as_index=False)["f1"]
            .agg(["first", "last"])
            .reset_index()
        )
        table = tables / "adaptive_robustness.tex"
        _save_table(
            summary,
            table,
            "Black-box and white-box adaptive robustness.",
            "tab:adaptive_robustness",
        )
        written.append(table)
        whitebox = (
            adaptive.sort_values("round")
            .groupby(["defense", "knowledge"], as_index=False)["f1"]
            .last()
        )
        whitebox = whitebox.pivot(index="defense", columns="knowledge", values="f1").reset_index()
        if {"black_box", "white_box"}.issubset(whitebox.columns):
            whitebox["delta"] = whitebox["white_box"] - whitebox["black_box"]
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
        averaged = budget.groupby(["budget_ms", "defense"], as_index=False)["f1"].mean()
        path = figures / "budget_sensitivity.png"
        _line(averaged, "budget_ms", "f1", "defense", path, "Labor budget (ms)", "Detection F1")
        written.append(path)

    ablation = _read_records(results, "component-ablation")
    if not ablation.empty:
        summary = (
            ablation.groupby("variant", as_index=False)["f1"]
            .mean()
            .sort_values("f1", ascending=False)
        )
        path = tables / "component_ablation.tex"
        _save_table(summary, path, "SPS component ablation.", "tab:component_ablation")
        written.append(path)

    cross_cell = _read_records(results, "cross-cell-robustness")
    if not cross_cell.empty:
        endpoints = (
            cross_cell.sort_values("round")
            .groupby(["dataset", "victim"])["f1"]
            .agg(start="first", end="last")
            .reset_index()
        )
        endpoints["delta"] = endpoints["end"] - endpoints["start"]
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
        for frame, filename, title in [
            (reliability, "reliability_heatmap.png", "Regime-conditional reliability"),
            (complementarity, "complementarity_matrix.png", "Skill complementarity"),
        ]:
            plt.figure(figsize=(7, 5))
            sns.heatmap(frame, vmin=0, vmax=1, cmap="viridis", annot=frame.shape[1] <= 4)
            plt.title(title)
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

    recovery = _read_records(results, "attack-type-recovery")
    if not recovery.empty:
        matrix = recovery.pivot_table(
            index="attack_type",
            columns="predicted_type",
            values="count",
            aggfunc="sum",
            fill_value=0,
        )
        plt.figure(figsize=(7, 5))
        sns.heatmap(matrix, annot=True, fmt="g", cmap="Blues")
        plt.tight_layout()
        path = figures / "attack_type_recovery.png"
        plt.savefig(path, dpi=300)
        plt.close()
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
            summary = frame.groupby(group, as_index=False)["f1"].mean()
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
        (figures / "attack_type_recovery.png", figures / "fig_typemix_recovery.png"),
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
