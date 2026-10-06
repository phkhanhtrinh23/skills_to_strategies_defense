from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from sps.types import Regime


@dataclass
class SkillProfile:
    key: str
    base_auc: float = 0.65
    decay_rate: float = 0.03
    counter: int = 0
    regressor: HistGradientBoostingRegressor | None = None
    history_x: list[np.ndarray] = field(default_factory=list)
    history_auc: list[float] = field(default_factory=list)

    def reliability(self, regime: Regime, apply_decay: bool = True) -> float:
        if self.regressor is not None and len(self.history_auc) >= 8:
            value = float(self.regressor.predict(regime.vector()[None, :])[0])
        else:
            # Family-specific quartile effects are initialized during construction.
            value = self.base_auc
        decay = (1 - self.decay_rate) ** self.counter if apply_decay else 1.0
        return float(np.clip(value * decay, 0.0, 1.0))

    def observe(self, regime: Regime, labels: np.ndarray, scores: np.ndarray) -> None:
        if len(np.unique(labels)) < 2:
            return
        self.history_x.append(regime.vector())
        self.history_auc.append(float(roc_auc_score(labels, scores)))

    def refit(self, window: int | None = None) -> None:
        if len(self.history_auc) < 8:
            self.counter = 0
            return
        start = -window if window else 0
        self.regressor = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=100, random_state=0
        ).fit(np.asarray(self.history_x[start:]), np.asarray(self.history_auc[start:]))
        self.base_auc = float(np.mean(self.history_auc[start:]))
        self.counter = 0


class ProfileStore:
    def __init__(self, keys: list[str]):
        long_tail = {"k1", "k2", "k3"}
        head = {"k4", "k5"}
        self.profiles: dict[str, SkillProfile] = {}
        for key in keys:
            base = 0.82 if key == "k12" else 0.70
            if key in long_tail:
                base = 0.77
            elif key in head:
                base = 0.72
            self.profiles[key] = SkillProfile(
                key, base_auc=base, decay_rate=0.02 + 0.005 * (int(key[1:]) % 4)
            )
        self.complementarity = np.eye(len(keys), dtype=float)
        self.keys = keys

    def reliability(self, key: str, regime: Regime, apply_decay: bool = True) -> float:
        profile = self.profiles[key]
        base = profile.reliability(regime, apply_decay=apply_decay)
        quartile = regime.popularity_quartile
        if key in {"k1", "k2", "k3"}:
            base += 0.05 * (2.5 - quartile)
        elif key in {"k4", "k5"}:
            base += 0.04 * (quartile - 2.5)
        return float(np.clip(base, 0, 1))

    def correlation(self, left: str, right: str) -> float:
        return float(self.complementarity[self.keys.index(left), self.keys.index(right)])

    def fit_complementarity(self, score_records: list[dict[str, np.ndarray]]) -> None:
        if not score_records:
            return
        columns = []
        for key in self.keys:
            columns.append(np.concatenate([record[key] for record in score_records]))
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = np.corrcoef(np.asarray(columns))
        self.complementarity = np.nan_to_num(matrix, nan=0.0)
        np.fill_diagonal(self.complementarity, 1.0)

    def select(
        self,
        candidates: list[str],
        regime: Regime,
        costs: dict[str, float],
        budget: float,
        lambda_cost: float,
        lambda_overlap: float,
        multipliers: dict[str, int] | None = None,
        use_reliability: bool = True,
        use_decay: bool = True,
    ) -> list[str]:
        selected: list[str] = []
        remaining = list(dict.fromkeys(candidates))
        spent = 0.0
        multipliers = multipliers or {}
        while remaining:
            ranked = []
            for key in remaining:
                effective_cost = costs[key] * max(1, multipliers.get(key, 1))
                overlap = sum(abs(self.correlation(key, other)) for other in selected)
                reliability = (
                    self.reliability(key, regime, apply_decay=use_decay) if use_reliability else 1.0
                )
                value = reliability - lambda_cost * effective_cost - lambda_overlap * overlap
                ranked.append((value, key, effective_cost))
            _, key, effective_cost = max(ranked, key=lambda row: (row[0], -int(row[1][1:])))
            remaining.remove(key)
            if spent + effective_cost <= budget:
                selected.append(key)
                spent += effective_cost
        return selected

    def update_counters(self, selected: list[str]) -> None:
        chosen = set(selected)
        for key, profile in self.profiles.items():
            profile.counter = profile.counter + 1 if key in chosen else max(0, profile.counter - 1)

    def refit(self, window: int) -> None:
        for profile in self.profiles.values():
            profile.refit(window)

    def save(self, path: str | Path) -> None:
        payload = {
            "keys": self.keys,
            "complementarity": self.complementarity.tolist(),
            "profiles": {
                key: {
                    "base_auc": profile.base_auc,
                    "decay_rate": profile.decay_rate,
                    "counter": profile.counter,
                    "history_x": [row.tolist() for row in profile.history_x],
                    "history_auc": profile.history_auc,
                }
                for key, profile in self.profiles.items()
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ProfileStore:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(payload["keys"])
        store.complementarity = np.asarray(payload["complementarity"], dtype=float)
        for key, values in payload["profiles"].items():
            profile = store.profiles[key]
            profile.base_auc = float(values["base_auc"])
            profile.decay_rate = float(values["decay_rate"])
            profile.counter = int(values["counter"])
            profile.history_x = [np.asarray(row, dtype=float) for row in values["history_x"]]
            profile.history_auc = [float(value) for value in values["history_auc"]]
            if len(profile.history_auc) >= 8:
                saved_counter = profile.counter
                profile.refit()
                profile.counter = saved_counter
        return store
