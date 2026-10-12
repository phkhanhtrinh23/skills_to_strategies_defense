from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from sps.defense.feedback import ObservableLabeler
from sps.defense.skills import SkillCatalog
from sps.metrics import threshold_at_fpr
from sps.types import DefenseOutput, PlatformFeedback, RoundObservation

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

    def run_round(self, observation: RoundObservation) -> DefenseOutput:
        score = self._score(observation)
        prediction = (score > self.threshold).astype(np.int8)
        cost = sum(self.catalog[key].cost_ms for key in self.keys)
        return DefenseOutput(score, prediction, list(self.keys), self.name, cost)

    def observe_feedback(self, observation: RoundObservation, feedback: PlatformFeedback) -> bool:
        return False


class AdaptiveMultiViewDefense(BaselineDefense):
    """MultiView whose aggregation weights are re-fit every ``every`` rounds.

    Weights are each skill's AUC above chance on the same observable labels as
    Skeptical Hold (confirmed audits, first decoy hits, audited-benign users and a
    sample of pre-episode accounts), pooled over the last ``every`` rounds.
    """

    def __init__(self, fpr_cap: float = 0.05, every: int = 10, seed: int = 0):
        super().__init__("multiview", fpr_cap)
        self.name = "adaptive-multiview"
        self.every = every
        self.seed = seed
        self.weights = np.ones(len(self.keys))
        self.labeler: ObservableLabeler | None = None
        self.window: list[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]] = []
        self.rounds = 0
        self._scores: dict[str, np.ndarray] = {}
        self._flags = np.zeros(0, dtype=np.int8)

    def _score(self, observation: RoundObservation) -> np.ndarray:
        self._scores = self.catalog.score_all(observation, list(self.keys))
        stacked = np.stack([self._scores[key] for key in self.keys])
        return self.weights @ stacked / max(self.weights.sum(), 1e-12)

    def run_round(self, observation: RoundObservation) -> DefenseOutput:
        if self.labeler is None:
            users = observation.matrix.shape[0]
            self.labeler = ObservableLabeler(
                observation.metadata.get("pre_episode_users", users), seed=self.seed
            )
        output = super().run_round(observation)
        self._flags = output.predictions
        return output

    def observe_feedback(self, observation: RoundObservation, feedback: PlatformFeedback) -> bool:
        if self.labeler is None:
            return False
        labels = self.labeler.label_round(observation, self._flags, feedback)
        self.window.append((self._scores, labels.users, labels.labels))
        self.window = self.window[-self.every :]
        self.rounds += 1
        if self.rounds % self.every:
            return False
        lift = []
        for key in self.keys:
            aucs = [
                roc_auc_score(truth, scores[key][users])
                for scores, users, truth in self.window
                if len(np.unique(truth)) == 2
            ]
            lift.append(max(float(np.mean(aucs)) - 0.5, 0.0) if aucs else 0.0)
        if sum(lift) > 0:
            self.weights = np.asarray(lift)
        return True


class NoDefense:
    """Control condition that retains every account and incurs no detector cost."""

    name = "none"

    def calibrate(self, observations: list[RoundObservation], labels: list[np.ndarray]) -> None:
        return None

    def run_round(self, observation: RoundObservation) -> DefenseOutput:
        scores = np.zeros(observation.matrix.shape[0], dtype=float)
        return DefenseOutput(scores, scores.astype(np.int8), [], "no_defense", 0.0)

    def observe_feedback(self, observation: RoundObservation, feedback: PlatformFeedback) -> bool:
        return False
