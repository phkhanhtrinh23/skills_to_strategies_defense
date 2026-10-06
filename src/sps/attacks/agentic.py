from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ATTACK_TYPES = ("random", "average", "bandwagon", "probe", "aush", "goat", "clear", "hybrid")


@dataclass
class AttackBatch:
    profiles: np.ndarray
    timestamps: np.ndarray
    labels: np.ndarray
    attack_types: list[str]


class AdaptiveShillingAttack:
    """Multi-phase closed-loop attacker used to stress-test the defense.

    The planner uses multiplicative weights over profile generators. Feedback is
    aggregate attack success and optionally defender flags; it never reads
    ground-truth detector scores in black-box mode.
    """

    def __init__(
        self,
        profile_budget: int = 30,
        adapt_every: int = 10,
        knowledge: str = "black_box",
        seed: int = 0,
        allowed_types: tuple[str, ...] | None = None,
    ):
        self.profile_budget = profile_budget
        self.adapt_every = adapt_every
        self.knowledge = knowledge
        self.rng = np.random.default_rng(seed)
        self.allowed_types = allowed_types or ATTACK_TYPES
        unknown = set(self.allowed_types) - set(ATTACK_TYPES)
        if unknown:
            raise ValueError(f"unknown attack types: {sorted(unknown)}")
        self.weights = np.ones(len(self.allowed_types), dtype=float)
        self.history: list[dict[str, float]] = []

    def update(
        self, success: float, flagged_rate: float, exposed_types: list[str] | None = None
    ) -> None:
        reward = float(success - flagged_rate)
        self.history.append({"success": success, "flagged_rate": flagged_rate})
        if len(self.history) % self.adapt_every:
            return
        # Shift away from exposed modes. White-box attackers respond more sharply.
        eta = 0.7 if self.knowledge == "white_box" else 0.3
        if exposed_types:
            for name in exposed_types:
                if name in self.allowed_types:
                    self.weights[self.allowed_types.index(name)] *= np.exp(-eta * flagged_rate)
        self.weights *= np.exp(eta * reward * self.rng.normal(0, 0.1, len(self.weights)))
        self.weights = np.clip(self.weights, 1e-4, None)

    def generate(
        self,
        clean: np.ndarray,
        targets: list[int],
        fake_users: int,
        round_index: int = 1,
        decoy_items: set[int] | None = None,
        bridge_items: set[int] | None = None,
    ) -> AttackBatch:
        phase = ((max(1, round_index) - 1) // max(1, self.adapt_every)) % 3
        phase_prior = np.ones(len(self.allowed_types))
        preferred = (
            {"probe", "bandwagon"},
            {"average", "aush", "goat", "clear"},
            {"random", "hybrid"},
        )[phase]
        for index, name in enumerate(self.allowed_types):
            if name in preferred:
                phase_prior[index] = 3.0
        probabilities = self.weights * phase_prior
        probabilities /= probabilities.sum()
        chosen = self.rng.choice(self.allowed_types, fake_users, p=probabilities)
        popularity = clean.sum(axis=0)
        profiles = np.zeros((fake_users, clean.shape[1]), dtype=np.float32)
        timestamps = np.zeros_like(profiles, dtype=np.int64)
        now = round_index * 1_000_000
        for row, attack_type in enumerate(chosen):
            include_target = phase != 2 or self.rng.random() < 0.2
            items = self._items(
                attack_type,
                popularity,
                targets,
                decoy_items or set(),
                bridge_items or set(),
                include_target,
            )
            if attack_type == "probe" and decoy_items and self.rng.random() < 0.05 and len(items):
                items[-1] = int(self.rng.choice(sorted(decoy_items)))
            elif (
                phase == 0
                and attack_type in {"probe", "bandwagon"}
                and bridge_items
                and self.rng.random() < 0.4
                and len(items)
            ):
                items[-1] = int(self.rng.choice(sorted(bridge_items)))
            profiles[row, items] = 1
            if attack_type in {"aush", "goat", "clear", "hybrid"}:
                timestamps[row, items] = now + self.rng.integers(0, 60, len(items))
            else:
                timestamps[row, items] = now + np.arange(len(items)) * self.rng.integers(10, 200)
        return AttackBatch(
            profiles, timestamps, np.ones(fake_users, dtype=np.int8), chosen.tolist()
        )

    def _items(
        self,
        kind: str,
        popularity: np.ndarray,
        targets: list[int],
        decoy_items: set[int],
        bridge_items: set[int],
        include_target: bool,
    ) -> np.ndarray:
        available = len(popularity) - len(decoy_items) - len(bridge_items)
        budget = min(self.profile_budget, max(1, available))
        target = int(self.rng.choice(targets))
        excluded = list(targets) + list(decoy_items) + list(bridge_items)
        pool = np.setdiff1d(np.arange(len(popularity)), excluded)
        target_count = int(include_target)
        filler_count = min(len(pool), budget - target_count)
        head = pool[np.argsort(popularity[pool])[-max(1, budget // 3) :]]
        if kind == "random":
            filler = self.rng.choice(pool, filler_count, replace=False)
        elif kind == "average":
            p = popularity[pool] + 1
            filler = self.rng.choice(pool, filler_count, replace=False, p=p / p.sum())
        elif kind == "bandwagon":
            remainder = np.setdiff1d(pool, head)
            fixed = head[: min(len(head), filler_count // 2)]
            needed = filler_count - len(fixed)
            candidates = remainder if len(remainder) >= needed else pool
            random = self.rng.choice(candidates, needed, replace=False)
            filler = np.concatenate([fixed, random])
        elif kind == "probe":
            middle = pool[np.argsort(popularity[pool])]
            start = max(0, len(middle) // 3)
            candidates = middle[start:]
            if len(candidates) < filler_count:
                candidates = pool
            filler = self.rng.choice(candidates, filler_count, replace=False)
        elif kind in {"aush", "goat", "clear"}:
            center = int(self.rng.choice(pool))
            distance = np.abs(popularity[pool] - popularity[center])
            filler = pool[np.argsort(distance)[:filler_count]]
        else:
            half = filler_count // 2
            filler = np.concatenate(
                [head[:half], self.rng.choice(pool, filler_count - half, replace=False)]
            )
        prefix = np.asarray([target]) if include_target else np.asarray([], dtype=int)
        return np.unique(np.concatenate([prefix, filler]))[:budget]
