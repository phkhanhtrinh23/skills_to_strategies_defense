from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from sps.types import Regime

# Prior reliabilities used only before calibration (no fitted regressor): profile
# skills favour long-tail targets, k4-k5 favour popular ones, and k12 is high.
LONG_TAIL_SKILLS = {"k1", "k2", "k3"}
HEAD_SKILLS = {"k4", "k5"}


def _prior_auc(key: str, quartile: int) -> float:
    if key == "k12":
        return 0.82
    if key in LONG_TAIL_SKILLS:
        return 0.77 + 0.05 * (2.5 - quartile)
    if key in HEAD_SKILLS:
        return 0.72 + 0.04 * (quartile - 2.5)
    return 0.70


@dataclass
class SkillProfile:
    """Skill Profile xi_k = (theta_auc_k(x), rho_k, Sigma_k) of Eq. (profile_record).

    ``intercept`` is the Skeptical Hold correction b_k; the regressor's trees are
    never changed online. ``counter`` is the recent-firing counter beta_{t,k}.
    """

    key: str
    decay_rate: float = 0.03
    counter: int = 0
    intercept: float = 0.0
    regressor: HistGradientBoostingRegressor | None = None
    history_x: list[np.ndarray] = field(default_factory=list)
    history_auc: list[float] = field(default_factory=list)

    def predicted_auc(self, regime: Regime) -> float:
        """theta_auc_k(x) before decay and before the Skeptical Hold intercept."""
        if self.regressor is not None:
            return float(self.regressor.predict(regime.vector()[None, :])[0])
        return _prior_auc(self.key, regime.popularity_quartile)

    def reliability(self, regime: Regime, apply_decay: bool = True) -> float:
        """Decayed reliability theta_auc_k(x) * (1 - rho_k)^beta of Eq. (profile_decay)."""
        value = float(np.clip(self.predicted_auc(regime) + self.intercept, 0.0, 1.0))
        decay = (1 - self.decay_rate) ** self.counter if apply_decay else 1.0
        return value * decay

    def observe(self, regime: Regime, labels: np.ndarray, scores: np.ndarray) -> float | None:
        if len(np.unique(labels)) < 2:
            return None
        auc = float(roc_auc_score(labels, scores))
        self.history_x.append(regime.vector())
        self.history_auc.append(auc)
        return auc

    def fit(self) -> None:
        """Offline fit of the gradient-boosted reliability regressor."""
        if len(self.history_auc) < 8:
            return
        self.regressor = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=100, random_state=0
        ).fit(np.asarray(self.history_x), np.asarray(self.history_auc))


def estimate_decay_rate(ratios: list[tuple[int, float]], maximum: float = 0.5) -> float:
    """Fit rho in AUC_t = theta(x_t) (1 - rho)^beta_t from (beta_t, AUC_t / theta(x_t)) pairs.

    Least squares through the origin on log ratios; a rising trend gives rho = 0.
    """
    pairs = [(beta, ratio) for beta, ratio in ratios if beta > 0 and ratio > 0]
    if not pairs:
        return 0.0
    beta = np.asarray([pair[0] for pair in pairs], dtype=float)
    log_ratio = np.log(np.asarray([pair[1] for pair in pairs], dtype=float))
    slope = float((beta @ log_ratio) / (beta @ beta))
    return float(np.clip(1 - np.exp(slope), 0.0, maximum))


class ProfileStore:
    def __init__(self, keys: list[str]):
        self.profiles: dict[str, SkillProfile] = {
            key: SkillProfile(key, decay_rate=0.02 + 0.005 * (int(key[1:]) % 4)) for key in keys
        }
        self.complementarity = np.eye(len(keys), dtype=float)
        self.keys = keys
        self.metadata: dict[str, object] = {}

    def reliability(self, key: str, regime: Regime, apply_decay: bool = True) -> float:
        return self.profiles[key].reliability(regime, apply_decay=apply_decay)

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

    def retrieval_score(
        self,
        key: str,
        selected: list[str],
        regime: Regime,
        charge_ms: float,
        lambda_cost: float,
        lambda_overlap: float,
        use_reliability: bool = True,
        use_decay: bool = True,
    ) -> float:
        """score_t(k) of Eq. (retrieval_score)."""
        overlap = sum(abs(self.correlation(key, other)) for other in selected)
        reliability = (
            self.reliability(key, regime, apply_decay=use_decay) if use_reliability else 1.0
        )
        return reliability - lambda_cost * charge_ms - lambda_overlap * overlap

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
        """Greedy profile-gated retrieval: rank by score_t, add each skill whose charge fits."""
        selected: list[str] = []
        remaining = list(dict.fromkeys(candidates))
        spent = 0.0
        multipliers = multipliers or {}
        while remaining:
            ranked = []
            for key in remaining:
                charge_ms = costs[key] * max(1, multipliers.get(key, 1))
                value = self.retrieval_score(
                    key,
                    selected,
                    regime,
                    charge_ms,
                    lambda_cost,
                    lambda_overlap,
                    use_reliability,
                    use_decay,
                )
                ranked.append((value, key, charge_ms))
            # Ties are broken by skill index (lower index first).
            _, key, charge_ms = max(ranked, key=lambda row: (row[0], -int(row[1][1:])))
            remaining.remove(key)
            if spent + charge_ms <= budget:
                selected.append(key)
                spent += charge_ms
        return selected

    def surrogate_diagnostics(
        self,
        candidates: list[str],
        selected: list[str],
        regime: Regime,
        costs: dict[str, float],
        budget: float,
        lambda_cost: float,
        lambda_overlap: float,
        multipliers: dict[str, int] | None = None,
    ) -> dict[str, float | bool]:
        """App. D diagnostics: monotonicity (A2) and the greedy-to-optimal ratio of g_t.

        Enumerates every budget-feasible subset of the candidate set (at most 2^12).
        """
        keys = list(dict.fromkeys(candidates))
        multipliers = multipliers or {}
        if not keys:
            return {"monotone": True, "greedy_value": 0.0, "optimal_value": 0.0}
        charges = np.asarray([costs[k] * max(1, multipliers.get(k, 1)) for k in keys])
        unary = np.asarray([self.reliability(k, regime) for k in keys]) - lambda_cost * charges
        index = [self.keys.index(k) for k in keys]
        pair = lambda_overlap * np.abs(self.complementarity[np.ix_(index, index)])
        np.fill_diagonal(pair, 0.0)
        monotone = bool(np.all(unary - pair.sum(axis=1) >= 0))
        masks = (np.arange(2 ** len(keys))[:, None] >> np.arange(len(keys))) & 1
        feasible = masks[masks @ charges <= budget + 1e-9].astype(float)
        values = feasible @ unary - 0.5 * np.einsum("si,ij,sj->s", feasible, pair, feasible)
        chosen = np.asarray([k in selected for k in keys], dtype=float)
        greedy = float(chosen @ unary - 0.5 * chosen @ pair @ chosen)
        return {"monotone": monotone, "greedy_value": greedy, "optimal_value": float(values.max())}

    def update_counters(self, selected: list[str]) -> None:
        chosen = set(selected)
        for key, profile in self.profiles.items():
            profile.counter = profile.counter + 1 if key in chosen else max(0, profile.counter - 1)

    def reset_counters(self) -> None:
        for profile in self.profiles.values():
            profile.counter = 0

    def correct_intercepts(
        self, terms: dict[str, list[tuple[Regime, float]]], bound: float
    ) -> dict[str, float]:
        """Skeptical Hold re-fit: b_k = clip(mean(AUC_hat - theta(x_s)), -bound, bound).

        ``terms`` holds, per skill, the (regime, observable AUC) of window rounds in
        which the skill ran. Skills without terms keep their current correction.
        """
        corrections = {}
        for key, rows in terms.items():
            if not rows:
                continue
            residual = np.mean([auc - self.profiles[key].predicted_auc(x) for x, auc in rows])
            self.profiles[key].intercept = float(np.clip(residual, -bound, bound))
            corrections[key] = self.profiles[key].intercept
        return corrections

    def save(self, path: str | Path) -> None:
        payload = {
            "keys": self.keys,
            "complementarity": self.complementarity.tolist(),
            "metadata": self.metadata,
            "profiles": {
                key: {
                    "decay_rate": profile.decay_rate,
                    "counter": profile.counter,
                    "intercept": profile.intercept,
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
        store.metadata = dict(payload.get("metadata", {}))
        for key, values in payload["profiles"].items():
            profile = store.profiles[key]
            profile.decay_rate = float(values["decay_rate"])
            profile.counter = int(values["counter"])
            profile.intercept = float(values.get("intercept", 0.0))
            profile.history_x = [np.asarray(row, dtype=float) for row in values["history_x"]]
            profile.history_auc = [float(value) for value in values["history_auc"]]
            profile.fit()
        return store
