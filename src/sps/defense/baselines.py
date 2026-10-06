from __future__ import annotations

import numpy as np

from sps.defense.skills import SkillCatalog
from sps.metrics import threshold_at_fpr
from sps.types import DefenseOutput, RoundObservation

BASELINE_SKILLS = {
    "fap": ("k1",),
    "rdma": ("k3",),
    "graphrfi": ("k10", "k11"),
    "dhagcn": ("k4", "k10"),
    "semanticshield": ("k7", "k9"),
    "llm-mad": ("k2", "k5", "k9"),
    "multiview": tuple(f"k{i}" for i in range(1, 13)),
}


class BaselineDefense:
    """Clean-room baseline adapters using the shared observable features."""

    def __init__(self, name: str, fpr_cap: float = 0.05, catalog: SkillCatalog | None = None):
        if name not in BASELINE_SKILLS:
            raise ValueError(f"unknown baseline {name!r}")
        self.name = name
        self.keys = BASELINE_SKILLS[name]
        self.fpr_cap = fpr_cap
        self.catalog = catalog or SkillCatalog()
        self.threshold = 0.5

    def calibrate(self, observations: list[RoundObservation], labels: list[np.ndarray]) -> None:
        clean = []
        for observation, truth in zip(observations, labels):
            score = self._score(observation)
            clean.extend(score[np.asarray(truth) == 0])
        if clean:
            self.threshold = threshold_at_fpr(np.asarray(clean), self.fpr_cap)

    def _score(self, observation: RoundObservation) -> np.ndarray:
        scores = self.catalog.score_all(observation, list(self.keys))
        return np.mean(np.stack(list(scores.values())), axis=0)

    def run_round(
        self, observation: RoundObservation, labels: np.ndarray | None = None
    ) -> DefenseOutput:
        score = self._score(observation)
        prediction = (score > self.threshold).astype(np.int8)
        cost = sum(self.catalog[key].cost_ms for key in self.keys)
        return DefenseOutput(score, prediction, list(self.keys), self.name, cost)


class NoDefense:
    """Control condition that retains every account and incurs no detector cost."""

    name = "none"

    def calibrate(self, observations: list[RoundObservation], labels: list[np.ndarray]) -> None:
        return None

    def run_round(
        self, observation: RoundObservation, labels: np.ndarray | None = None
    ) -> DefenseOutput:
        scores = np.zeros(observation.matrix.shape[0], dtype=float)
        return DefenseOutput(scores, scores.astype(np.int8), [], "no_defense", 0.0)
