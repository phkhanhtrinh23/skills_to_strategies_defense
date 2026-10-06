from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sps.types import Role, RoundObservation


@dataclass(frozen=True)
class Strategy:
    key: str
    roles: tuple[Role, ...]
    candidates: tuple[str, ...]


STRATEGIES = {
    "honeypot_trap": Strategy(
        "honeypot_trap", (Role.HONEYPOT_OPERATOR,) + (Role.TRUST_UPDATER,) * 4, ("k12",)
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

ROLE_COSTS_MS = {
    Role.PROFILE_AUDITOR: 1.5,
    Role.GROUP_INVESTIGATOR: 6.0,
    Role.SEQUENCE_ANALYST: 15.3,
    Role.HONEYPOT_OPERATOR: 0.3,
    Role.TRUST_UPDATER: 2.1,
    Role.REST: 0.0,
}


def dispatch(
    observation: RoundObservation,
    *,
    bridge_threshold: int = 2,
    burst_threshold: int = 3,
    validator_drop: float = 0.08,
) -> Strategy:
    """Deterministic, auditable first-match dispatch over observable signals."""
    delta = observation.delta
    if observation.decoy_items and delta[:, sorted(observation.decoy_items)].sum() > 0:
        return STRATEGIES["honeypot_trap"]
    if (
        observation.bridge_items
        and delta[:, sorted(observation.bridge_items)].sum() >= bridge_threshold
    ):
        return STRATEGIES["reconnaissance_watch"]
    if observation.target_items:
        per_user = delta[:, sorted(observation.target_items)].sum(axis=1)
        if np.count_nonzero(per_user) >= burst_threshold:
            return STRATEGIES["volley_containment"]
    drop = observation.validator_score - observation.previous_validator_score
    if observation.recent_volley and drop <= -validator_drop:
        return STRATEGIES["stealth_reset_counter"]
    return STRATEGIES["trust_decay_audit"]


def skill_multipliers(strategy: Strategy) -> dict[str, int]:
    result: dict[str, int] = {}
    for skill in strategy.candidates:
        result[skill] = sum(skill in ROLE_FAMILIES[role] for role in strategy.roles)
    return result
