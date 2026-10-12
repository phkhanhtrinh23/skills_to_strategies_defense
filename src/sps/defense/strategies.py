from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sps.types import Role, RoundObservation


@dataclass(frozen=True)
class Strategy:
    key: str
    roles: tuple[Role, ...]
    candidates: tuple[str, ...]


STRATEGIES = {
    "honeypot_trap": Strategy(
        "honeypot_trap",
        (Role.HONEYPOT_OPERATOR,) + (Role.TRUST_UPDATER,) * 4 + (Role.REST,),
        ("k12",),
    ),
    "reconnaissance_watch": Strategy(
        "reconnaissance_watch",
        (
            Role.HONEYPOT_OPERATOR,
            Role.PROFILE_AUDITOR,
            Role.PROFILE_AUDITOR,
            Role.TRUST_UPDATER,
            Role.REST,
            Role.REST,
        ),
        ("k1", "k2", "k5", "k12"),
    ),
    "volley_containment": Strategy(
        "volley_containment",
        (Role.GROUP_INVESTIGATOR,) * 3 + (Role.PROFILE_AUDITOR, Role.TRUST_UPDATER, Role.REST),
        ("k3", "k4", "k6", "k10"),
    ),
    "stealth_reset_counter": Strategy(
        "stealth_reset_counter",
        (Role.SEQUENCE_ANALYST,) * 2
        + (Role.GROUP_INVESTIGATOR,) * 2
        + (Role.TRUST_UPDATER, Role.REST),
        ("k7", "k8", "k9"),
    ),
    "trust_decay_audit": Strategy(
        "trust_decay_audit",
        (Role.PROFILE_AUDITOR,) * 2
        + (Role.GROUP_INVESTIGATOR, Role.SEQUENCE_ANALYST, Role.TRUST_UPDATER, Role.REST),
        tuple(f"k{i}" for i in range(1, 13)),
    ),
}


ROLE_FAMILIES = {
    Role.PROFILE_AUDITOR: {"k1", "k2", "k3"},
    Role.GROUP_INVESTIGATOR: {"k4", "k5", "k6", "k10", "k11"},
    Role.SEQUENCE_ANALYST: {"k7", "k8", "k9"},
    Role.HONEYPOT_OPERATOR: {"k12"},
    Role.TRUST_UPDATER: set(),
    Role.REST: set(),
}

ROLE_NAMES = {
    Role.PROFILE_AUDITOR: "Profile-Auditor",
    Role.GROUP_INVESTIGATOR: "Group-Investigator",
    Role.SEQUENCE_ANALYST: "Sequence-Analyst",
    Role.HONEYPOT_OPERATOR: "Honeypot-Operator",
    Role.TRUST_UPDATER: "Trust-Updater",
    Role.REST: "Rest",
}

# Family charge of Table S2: the summed cost of a role's skills. Trust-Updater work
# (propagation and trust update) is not charged to the labor budget.
ROLE_COSTS_MS = {
    Role.PROFILE_AUDITOR: 1.5,
    Role.GROUP_INVESTIGATOR: 23.0,
    Role.SEQUENCE_ANALYST: 15.3,
    Role.HONEYPOT_OPERATOR: 0.3,
    Role.TRUST_UPDATER: 0.0,
    Role.REST: 0.0,
}


@dataclass(frozen=True)
class TriggerThresholds:
    """Validation-selected trigger values of Table S3."""

    bridge: float = 2  # theta_b, RW: new bridge interactions
    focal_users: float = 3  # kappa, VC: users on the highest-increment item
    validator_drop: float = 0.08  # theta_s, SRC: validator-score drop

    def scaled(self, name: str, factor: float) -> TriggerThresholds:
        return replace(self, **{name: getattr(self, name) * factor})


def dispatch(
    observation: RoundObservation, thresholds: TriggerThresholds | None = None
) -> Strategy:
    """Deterministic, auditable first-match dispatch over observable signals."""
    thresholds = thresholds or TriggerThresholds()
    delta = observation.delta
    if observation.decoy_items and delta[:, sorted(observation.decoy_items)].sum() > 0:
        return STRATEGIES["honeypot_trap"]
    if (
        observation.bridge_items
        and delta[:, sorted(observation.bridge_items)].sum() >= thresholds.bridge
    ):
        return STRATEGIES["reconnaissance_watch"]
    if delta.size and delta.sum() > 0:
        focal = int(np.argmax(delta.sum(axis=0)))
        if np.count_nonzero(delta[:, focal]) >= thresholds.focal_users:
            return STRATEGIES["volley_containment"]
    drop = observation.validator_score - observation.previous_validator_score
    if observation.recent_volley and drop <= -thresholds.validator_drop:
        return STRATEGIES["stealth_reset_counter"]
    return STRATEGIES["trust_decay_audit"]


def skill_multipliers(strategy: Strategy) -> dict[str, int]:
    """n_k(d_t): the number of role slots in the template whose family contains k."""
    result: dict[str, int] = {}
    for skill in strategy.candidates:
        result[skill] = sum(skill in ROLE_FAMILIES[role] for role in strategy.roles)
    return result


def charge(cost_ms: float, multiplier: int) -> float:
    """Labor charge max{1, n_k} c_k of Eq. (labour_budget)."""
    return cost_ms * max(1, multiplier)
