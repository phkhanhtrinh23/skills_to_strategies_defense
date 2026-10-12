from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

from sps.defense.feedback import ObservableLabeler, RoundLabels, proxy_f1
from sps.defense.planning import (
    DeterministicPlanner,
    OpenAICompatiblePlanner,
    Planner,
    RandomStrategyPlanner,
)
from sps.defense.profiles import ProfileStore
from sps.defense.skills import SkillCatalog
from sps.defense.strategies import STRATEGIES, TriggerThresholds, charge, skill_multipliers
from sps.metrics import threshold_at_fpr
from sps.types import DefenseOutput, PlatformFeedback, Regime, RoundObservation


@dataclass
class SPSConfig:
    budget_ms: float = 80.0
    fpr_cap: float = 0.05
    trust_rate: float = 0.18  # gamma_tau
    propagation: float = 0.10  # gamma_p
    window: int = 10  # W
    drift_threshold: float = 0.05  # Delta_F
    lambda_cost: float = 0.004
    lambda_overlap: float = 0.08
    bridge_threshold: float = 2  # theta_b
    focal_threshold: float = 3  # kappa
    validator_threshold: float = 0.08  # theta_s
    audit_fraction: float = 0.05  # a
    intercept_bound: float = 0.1  # b_max
    negative_sample: int = 200
    sh_trigger: str = "proxy"  # proxy | oracle | off
    planner: str = "deterministic"  # deterministic | llm | random
    llm_model: str = "qwen2.5-32b-instruct"
    prompt_variant: str = "goal_focused"
    trace_style: str = "reflexion"
    retrieval: str = "greedy"  # greedy | all | random | best_single
    use_profiles: bool = True
    use_strategies: bool = True
    use_decay: bool = True
    use_complementarity: bool = True
    use_cost: bool = True
    include_honeypot: bool = True
    seed: int = 0

    @property
    def thresholds(self) -> TriggerThresholds:
        return TriggerThresholds(
            self.bridge_threshold, self.focal_threshold, self.validator_threshold
        )


@dataclass
class _RoundMemory:
    regime: Regime
    scores: dict[str, np.ndarray]
    labels: RoundLabels | None = None
    oracle_f1: float | None = None


@dataclass
class _HoldState:
    rounds: list[_RoundMemory] = field(default_factory=list)
    proxy_history: list[float | None] = field(default_factory=list)
    last_firing: int = -(10**9)
    firings: int = 0


class SPSDefense:
    def __init__(
        self,
        config: SPSConfig | None = None,
        catalog: SkillCatalog | None = None,
        planner: Planner | None = None,
        profiles: ProfileStore | None = None,
    ):
        self.config = config or SPSConfig()
        self.catalog = catalog or SkillCatalog()
        self.profiles = profiles or ProfileStore(self.catalog.keys())
        thresholds = self.config.thresholds
        if planner is not None:
            self.planner = planner
        elif self.config.planner == "deterministic":
            self.planner = DeterministicPlanner(thresholds)
        elif self.config.planner == "random":
            self.planner = RandomStrategyPlanner(self.config.seed)
        elif self.config.planner == "llm":
            self.planner = OpenAICompatiblePlanner(
                self.config.llm_model,
                prompt_variant=self.config.prompt_variant,
                trace_style=self.config.trace_style,
                thresholds=thresholds,
            )
        else:
            raise ValueError("planner must be 'deterministic', 'llm' or 'random'")
        self.rng = np.random.default_rng(self.config.seed)
        self.trust: np.ndarray | None = None
        self.shadow_trust: np.ndarray | None = None
        self.recall_flags: set[int] = set()
        self.labeler: ObservableLabeler | None = None
        self.hold = _HoldState()
        self.threshold = 0.5
        self._last_round: _RoundMemory | None = None
        self._last_flags = np.zeros(0, dtype=np.int8)

    def calibrate(self, observations: list[RoundObservation], labels: list[np.ndarray]) -> None:
        """Set eta to the benign (1 - alpha) quantile of weighted validation scores."""
        clean_scores = []
        for observation, truth in zip(observations, labels):
            scores = self.catalog.score_all(observation)
            regime = observation.regime()
            weights = {key: self.profiles.reliability(key, regime) for key in scores}
            aggregate = sum(weights[key] * scores[key] for key in scores)
            aggregate = aggregate / max(sum(weights.values()), 1e-12)
            clean_scores.extend(aggregate[np.asarray(truth) == 0])
        if clean_scores:
            self.threshold = threshold_at_fpr(np.asarray(clean_scores), self.config.fpr_cap)

    def _retrieve(
        self, candidates: list[str], regime: Regime, multipliers: dict[str, int]
    ) -> list[str]:
        costs = self.catalog.costs()
        mode = self.config.retrieval
        if mode == "all":
            return list(candidates)
        if mode == "random":
            order = self.rng.permutation(candidates).tolist()
            selected, spent = [], 0.0
            for key in order:
                cost = charge(costs[key], multipliers.get(key, 1))
                if spent + cost <= self.config.budget_ms:
                    selected.append(key)
                    spent += cost
            return selected
        if mode == "best_single":
            return [max(candidates, key=lambda key: self.profiles.reliability(key, regime, False))]
        return self.profiles.select(
            candidates,
            regime,
            costs,
            self.config.budget_ms,
            self.config.lambda_cost if self.config.use_cost else 0.0,
            self.config.lambda_overlap if self.config.use_complementarity else 0.0,
            multipliers,
            use_reliability=self.config.use_profiles,
            use_decay=self.config.use_decay,
        )

    def _weights(self, keys: list[str], regime: Regime) -> dict[str, float]:
        if not self.config.use_profiles:
            return {key: 1.0 for key in keys}
        return {
            key: self.profiles.reliability(key, regime, apply_decay=self.config.use_decay)
            for key in keys
        }

    def _decide(
        self, matrix: np.ndarray, scores: dict[str, np.ndarray], weights: dict[str, float], trust
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evidence (Eq. evidence), propagation and trust update (Eq. S-trust)."""
        users = matrix.shape[0]
        total = sum(weights[key] for key in scores)
        evidence = np.zeros(users)
        if total > 0:
            evidence = sum(weights[key] * scores[key] for key in scores) / total
        evidence = self._propagate(matrix, evidence, self.config.propagation)
        trust[:users] = np.clip(trust[:users] - self.config.trust_rate * evidence, 0, 1)
        return evidence, np.maximum(evidence, 1 - trust[:users])

    def run_round(self, observation: RoundObservation) -> DefenseOutput:
        timings: dict[str, float] = {}
        clock = time.perf_counter()
        users = observation.matrix.shape[0]
        if self.trust is None:
            self.trust = np.ones(users)
            self.shadow_trust = np.ones(users)
            self.labeler = ObservableLabeler(
                observation.metadata.get("pre_episode_users", users),
                self.config.negative_sample,
                self.config.seed,
            )
        elif len(self.trust) < users:
            pad = users - len(self.trust)
            self.trust = np.pad(self.trust, (0, pad), constant_values=1)
            self.shadow_trust = np.pad(self.shadow_trust, (0, pad), constant_values=1)
        strategy = (
            self.planner.choose(observation)
            if self.config.use_strategies
            else STRATEGIES["trust_decay_audit"]
        )
        timings["planning_ms"] = (time.perf_counter() - clock) * 1000

        clock = time.perf_counter()
        regime = observation.regime()
        multipliers = skill_multipliers(strategy)
        candidates = list(strategy.candidates)
        if not self.config.include_honeypot:
            candidates = [key for key in candidates if key != "k12"]
        selected = self._retrieve(candidates, regime, multipliers)
        diagnostics = self.profiles.surrogate_diagnostics(
            candidates,
            selected,
            regime,
            self.catalog.costs(),
            self.config.budget_ms,
            self.config.lambda_cost,
            self.config.lambda_overlap,
            multipliers,
        )
        timings["retrieval_ms"] = (time.perf_counter() - clock) * 1000

        clock = time.perf_counter()
        skill_scores = self.catalog.score_all(observation, selected)
        timings["detectors_ms"] = (time.perf_counter() - clock) * 1000

        clock = time.perf_counter()
        weights = self._weights(selected, regime)
        _, anomaly = self._decide(observation.matrix, skill_scores, weights, self.trust)
        predictions = (anomaly > self.threshold).astype(np.int8)
        # Shadow decision without k12 defines F_s, the non-decoy flags of the proxy recall.
        others = {key: value for key, value in skill_scores.items() if key != "k12"}
        _, shadow = self._decide(observation.matrix, others, weights, self.shadow_trust)
        self.recall_flags.update(int(user) for user in np.flatnonzero(shadow > self.threshold))
        timings["propagation_ms"] = (time.perf_counter() - clock) * 1000

        clock = time.perf_counter()
        if self.config.use_decay:
            self.profiles.update_counters(selected)
        self._last_round = _RoundMemory(regime, skill_scores)
        self._last_flags = predictions
        timings["memory_ms"] = (time.perf_counter() - clock) * 1000
        cost = sum(charge(self.catalog[key].cost_ms, multipliers.get(key, 1)) for key in selected)
        return DefenseOutput(
            anomaly,
            predictions,
            selected,
            strategy.key,
            cost,
            {
                "reliability": {key: self.profiles.reliability(key, regime) for key in selected},
                "planner_valid": getattr(self.planner, "last_valid", True),
                "timings": timings,
                "surrogate": diagnostics,
            },
        )

    def observe_feedback(self, observation: RoundObservation, feedback: PlatformFeedback) -> bool:
        """End-of-round Skeptical Hold check (Alg. 1, lines 15-17). Returns True if SH fired."""
        if self._last_round is None or self.labeler is None:
            return False
        memory = self._last_round
        memory.labels = self.labeler.label_round(
            observation, self._last_flags, feedback, self.recall_flags
        )
        memory.oracle_f1 = feedback.oracle_f1
        state = self.hold
        state.rounds.append(memory)
        window = self.config.window
        state.rounds = state.rounds[-2 * window :]
        current = self._window_signal(state.rounds[-window:])
        state.proxy_history.append(current)
        if self.config.sh_trigger == "off" or len(state.proxy_history) < 2 * window:
            return False
        # After a firing, wait one full window so the next comparison sees fresh rounds.
        if len(state.proxy_history) - state.last_firing < window:
            return False
        previous = state.proxy_history[-1 - window]
        if previous is None or current is None or previous - current < self.config.drift_threshold:
            return False
        self._refit(state.rounds[-window:])
        state.last_firing = len(state.proxy_history)
        state.firings += 1
        return True

    def _window_signal(self, rounds: list[_RoundMemory]) -> float | None:
        if self.config.sh_trigger == "oracle":
            values = [row.oracle_f1 for row in rounds if row.oracle_f1 is not None]
            return float(np.mean(values)) if values else None
        return proxy_f1([row.labels for row in rounds], self.config.audit_fraction > 0)

    def _refit(self, rounds: list[_RoundMemory]) -> None:
        terms: dict[str, list[tuple[Regime, float]]] = {key: [] for key in self.catalog}
        for row in rounds:
            labels = row.labels
            if labels is None or len(np.unique(labels.labels)) < 2:
                continue
            for key, scores in row.scores.items():
                auc = float(roc_auc_score(labels.labels, scores[labels.users]))
                terms[key].append((row.regime, auc))
        self.profiles.correct_intercepts(terms, self.config.intercept_bound)
        self.profiles.reset_counters()

    @property
    def proxy_series(self) -> list[float | None]:
        return list(self.hold.proxy_history)

    @staticmethod
    def _propagate(matrix: np.ndarray, evidence: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """One-hop propagation over C = R R^T with a zero diagonal, without forming C."""
        support = (matrix * matrix).sum(axis=1)
        neighbour_sum = matrix @ (matrix.T @ evidence) - support * evidence
        degree = matrix @ matrix.sum(axis=0) - support
        propagated = np.divide(
            neighbour_sum, degree, out=np.zeros_like(evidence, dtype=float), where=degree > 0
        )
        return np.clip((1 - strength) * evidence + strength * propagated, 0, 1)
