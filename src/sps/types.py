from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class VictimFamily(str, Enum):
    MF = "mf"
    GCN = "gcn"
    GCL = "gcl"


class Role(str, Enum):
    PROFILE_AUDITOR = "PA"
    SEQUENCE_ANALYST = "SA"
    GROUP_INVESTIGATOR = "GI"
    HONEYPOT_OPERATOR = "HO"
    TRUST_UPDATER = "TU"
    REST = "RS"


@dataclass(frozen=True)
class Regime:
    popularity_quartile: int
    density: float
    victim_family: VictimFamily
    mean_support: float
    progress: float

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> Regime:
        families = (VictimFamily.MF, VictimFamily.GCN, VictimFamily.GCL)
        return cls(
            round(float(vector[0]) * 3) + 1,
            float(vector[1]),
            families[int(np.clip(round(vector[2] * 2), 0, 2))],
            float(np.expm1(vector[3] * 5)),
            float(vector[4]),
        )

    def vector(self) -> np.ndarray:
        family = {VictimFamily.MF: 0.0, VictimFamily.GCN: 0.5, VictimFamily.GCL: 1.0}
        return np.asarray(
            [
                (self.popularity_quartile - 1) / 3,
                self.density,
                family[self.victim_family],
                np.log1p(self.mean_support) / 5,
                self.progress,
            ],
            dtype=float,
        )


@dataclass
class RoundObservation:
    matrix: np.ndarray
    previous_matrix: np.ndarray
    timestamps: np.ndarray | None
    target_items: set[int]
    bridge_items: set[int]
    decoy_items: set[int]
    round_index: int
    total_rounds: int
    victim_family: VictimFamily
    validator_score: float = 1.0
    previous_validator_score: float = 1.0
    recent_volley: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def delta(self) -> np.ndarray:
        old = np.zeros_like(self.matrix)
        rows = min(self.previous_matrix.shape[0], self.matrix.shape[0])
        cols = min(self.previous_matrix.shape[1], self.matrix.shape[1])
        old[:rows, :cols] = self.previous_matrix[:rows, :cols]
        return np.clip(self.matrix - old, 0, 1)

    def regime(self) -> Regime:
        delta = self.delta
        mass = delta.sum(axis=0)
        touched = np.flatnonzero(mass)
        popularity = self.previous_matrix.sum(axis=0)
        if touched.size:
            focal = int(touched[np.argmax(mass[touched])])
            rank = float((popularity <= popularity[focal]).mean())
            quartile = min(4, max(1, int(np.ceil(rank * 4))))
        else:
            quartile = 2
        new_rows = delta[delta.sum(axis=1) > 0]
        support = float(new_rows.sum(axis=1).mean()) if len(new_rows) else 0.0
        return Regime(
            quartile,
            float(self.matrix.mean()),
            self.victim_family,
            support,
            self.round_index / max(1, self.total_rounds),
        )


@dataclass
class DefenseOutput:
    scores: np.ndarray
    predictions: np.ndarray
    selected_skills: list[str]
    strategy: str
    cost_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlatformFeedback:
    """Online labels the platform reveals after a round (threat model, Sec. III-C).

    ``audited`` are the sampled flagged users sent to moderation, ``audit_positive``
    their confirmed-attacker outcomes. Decoy hits are read by the defender itself
    from the observation. ``oracle_f1`` is filled only for the oracle-trigger
    reference run and is never read by the default proxy trigger.
    """

    audited: np.ndarray
    audit_positive: np.ndarray
    oracle_f1: float | None = None

    @classmethod
    def empty(cls) -> PlatformFeedback:
        return cls(np.zeros(0, dtype=int), np.zeros(0, dtype=bool))
