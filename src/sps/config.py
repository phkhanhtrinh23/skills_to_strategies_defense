from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {"run", "data", "model", "attack", "defense", "evaluation"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"configuration is missing sections: {sorted(missing)}")
    defense = config["defense"]
    if float(defense["budget_ms"]) <= 0:
        raise ValueError("defense.budget_ms must be positive")
    if not 0 < float(defense["fpr_cap"]) < 1:
        raise ValueError("defense.fpr_cap must be between zero and one")
    if int(config["attack"]["rounds"]) <= 0:
        raise ValueError("attack.rounds must be positive")
