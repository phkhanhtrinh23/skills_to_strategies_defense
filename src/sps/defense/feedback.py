"""Observable-label bookkeeping shared by Skeptical Hold and AdaptiveMultiView.

Positives are confirmed audits and first decoy hits; negatives are audited-benign
users plus a uniform sample of unflagged accounts that predate the episode
(App. B, SH re-fit). Ground-truth labels are never read here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sps.types import PlatformFeedback, RoundObservation


@dataclass
class RoundLabels:
    audited: int
    audit_positive: int
    decoy_first_hits: np.ndarray
    decoy_recalled: int
    users: np.ndarray
    labels: np.ndarray


@dataclass
class ObservableLabeler:
    """Tracks decoy engagement and flags across rounds and builds per-round labels."""

    pre_episode_users: int
    negative_sample: int = 200
    seed: int = 0
    decoy_engaged: set[int] = field(default_factory=set)
    ever_flagged: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def first_decoy_hits(self, observation: RoundObservation) -> np.ndarray:
        if not observation.decoy_items:
            return np.zeros(0, dtype=int)
        touching = np.flatnonzero(
            observation.matrix[:, sorted(observation.decoy_items)].sum(axis=1)
        )
        fresh = [int(user) for user in touching if int(user) not in self.decoy_engaged]
        self.decoy_engaged.update(fresh)
        return np.asarray(fresh, dtype=int)

    def label_round(
        self,
        observation: RoundObservation,
        flagged: np.ndarray,
        feedback: PlatformFeedback,
        recall_flags: set[int] | None = None,
    ) -> RoundLabels:
        """Build round-s labels. ``recall_flags`` is F_s, the non-k12 flags up to round s."""
        self.ever_flagged.update(int(user) for user in np.flatnonzero(flagged))
        hits = self.first_decoy_hits(observation)
        audited = np.asarray(feedback.audited, dtype=int)
        positive = np.asarray(feedback.audit_positive, dtype=bool)
        users = [*audited[positive].tolist(), *hits.tolist()]
        labels = [1] * len(users)
        negatives = set(audited[~positive].tolist())
        pool = np.asarray(
            [
                user
                for user in range(min(self.pre_episode_users, len(flagged)))
                if user not in self.ever_flagged and user not in self.decoy_engaged
            ],
            dtype=int,
        )
        if len(pool):
            size = min(len(pool), self.negative_sample)
            negatives.update(self.rng.choice(pool, size, replace=False).tolist())
        negatives -= set(users)
        users.extend(sorted(negatives))
        labels.extend([0] * len(negatives))
        recalled = len(set(hits.tolist()) & (recall_flags or set()))
        return RoundLabels(
            len(audited),
            int(positive.sum()),
            hits,
            recalled,
            np.asarray(users, dtype=int),
            np.asarray(labels, dtype=int),
        )


def proxy_f1(window: list[RoundLabels], use_precision: bool) -> float | None:
    """Windowed proxy F1 of Eq. (proxy_f1); None when a needed denominator is zero.

    Without an audit budget the trigger reads the decoy recall alone.
    """
    hits = sum(len(row.decoy_first_hits) for row in window)
    if hits == 0:
        return None
    recall = sum(row.decoy_recalled for row in window) / hits
    if not use_precision:
        return recall
    audited = sum(row.audited for row in window)
    if audited == 0:
        return None
    precision = sum(row.audit_positive for row in window) / audited
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
