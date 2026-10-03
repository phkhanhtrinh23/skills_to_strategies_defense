from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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


def build_report(results_dir: str | Path, output_dir: str | Path) -> list[Path]:
    """Build every available publication artifact from raw records."""
    results, output = Path(results_dir), Path(output_dir)
    figures, tables = output / "figures", output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    detection = _read_records(results, "detection-performance")
    if not detection.empty:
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

    recovery = _read_records(results, "attack-type-recovery")
    if not recovery.empty:
        matrix = recovery.pivot_table(
            index="attack_type",
            columns="predicted_strategy",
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
        ("simulator-transfer", "simulator_transfer.tex", "simulator"),
        ("knowledge-lifecycle", "knowledge_lifecycle.tex", "host"),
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
    return written
