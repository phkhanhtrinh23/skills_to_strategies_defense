from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any


def preflight(config: dict[str, Any]) -> dict[str, list[str]]:
    """Check local prerequisites without starting an experiment."""
    missing: list[str] = []
    warnings: list[str] = []
    mode = config["run"].get("mode", "smoke")
    data = config["data"]
    datasets = data.get("datasets", [data.get("dataset", "synthetic")])
    if mode == "benchmark":
        root = Path(data.get("root", "data/raw"))
        for dataset in datasets:
            if dataset == "synthetic":
                continue
            candidates = (root / dataset / "interactions.tsv", root / dataset / "interactions.csv")
            if not any(path.exists() for path in candidates):
                missing.append(f"dataset {dataset}: expected interactions.tsv or interactions.csv")
        calibration = config.get("calibration", {})
        profile_path = calibration.get("profile_path")
        if not profile_path or not Path(profile_path).exists():
            missing.append("default calibrated Skill Profile JSON")
        for runs, path in calibration.get("profile_paths_by_runs", {}).items():
            if not Path(path).exists():
                missing.append(f"calibrated Skill Profile JSON for {runs} runs")
        for factor, path in calibration.get("profile_paths_loo", {}).items():
            if not Path(path).exists():
                missing.append(f"leave-one-out Skill Profile JSON for {factor}")
        if config["model"].get("backend") == "torch" and importlib.util.find_spec("torch") is None:
            missing.append("PyTorch benchmark extra")
        if config["defense"].get("planner") == "llm":
            if importlib.util.find_spec("openai") is None:
                missing.append("OpenAI-compatible client extra")
            if not os.getenv("OPENAI_API_KEY"):
                missing.append("OPENAI_API_KEY for the configured planner endpoint")
        warnings.append(
            "Local Agent4SR/CheatAgent generators and clean-room baselines are interface controls; "
            "exact third-party reproduction requires their official implementations or traces."
        )
    return {"missing": missing, "warnings": warnings}
