from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sps.defense.planning import DeterministicPlanner, OpenAICompatiblePlanner, Planner
from sps.defense.profiles import ProfileStore
from sps.defense.skills import SkillCatalog
from sps.defense.strategies import STRATEGIES, skill_multipliers
from sps.metrics import threshold_at_fpr
from sps.types import DefenseOutput, RoundObservation


@dataclass
class SPSConfig:
    budget_ms: float = 80.0
    fpr_cap: float = 0.05
    trust_rate: float = 0.18
    trust_threshold: float = 0.5
    window: int = 10
    drift_threshold: float = 0.05
    lambda_cost: float = 0.004
    lambda_overlap: float = 0.08
    planner: str = "deterministic"
    llm_model: str = "qwen2.5-32b-instruct"
    prompt_variant: str = "goal_focused"
    trace_style: str = "reflexion"
    use_profiles: bool = True
    use_strategies: bool = True
    use_decay: bool = True
    use_complementarity: bool = True
    use_cost: bool = True
    include_honeypot: bool = True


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
        if planner is not None:
            self.planner = planner
        elif self.config.planner == "deterministic":
            self.planner = DeterministicPlanner()
        elif self.config.planner == "llm":
            self.planner = OpenAICompatiblePlanner(
                self.config.llm_model,
                prompt_variant=self.config.prompt_variant,
                trace_style=self.config.trace_style,
            )
        else:
            raise ValueError("planner must be 'deterministic' or 'llm'")
        self.trust: np.ndarray | None = None
        self.f1_history: list[float] = []
        self.threshold = 0.5

    def calibrate(self, observations: list[RoundObservation], labels: list[np.ndarray]) -> None:
        records: list[dict[str, np.ndarray]] = []
        clean_scores = []
        for observation, truth in zip(observations, labels):
            scores = self.catalog.score_all(observation)
            records.append(scores)
            regime = observation.regime()
            aggregate = np.zeros(len(truth))
            weight_sum = 0.0
            for key, values in scores.items():
                self.profiles.profiles[key].observe(regime, truth, values)
                weight = self.profiles.reliability(key, regime)
                aggregate += weight * values
                weight_sum += weight
            aggregate /= max(weight_sum, 1e-12)
            clean_scores.extend(aggregate[np.asarray(truth) == 0])
        for profile in self.profiles.profiles.values():
            profile.refit()
        self.profiles.fit_complementarity(records)
        if clean_scores:
            self.threshold = threshold_at_fpr(np.asarray(clean_scores), self.config.fpr_cap)

    def run_round(
        self, observation: RoundObservation, labels: np.ndarray | None = None
    ) -> DefenseOutput:
        users = observation.matrix.shape[0]
        if self.trust is None:
            self.trust = np.ones(users)
        elif len(self.trust) < users:
            self.trust = np.pad(self.trust, (0, users - len(self.trust)), constant_values=1)
        strategy = (
            self.planner.choose(observation)
            if self.config.use_strategies
            else STRATEGIES["trust_decay_audit"]
        )
        multipliers = skill_multipliers(strategy)
        candidates = list(strategy.candidates)
        if not self.config.include_honeypot:
            candidates = [key for key in candidates if key != "k12"]
        selected = self.profiles.select(
            candidates,
            observation.regime(),
            self.catalog.costs(),
            self.config.budget_ms,
            self.config.lambda_cost if self.config.use_cost else 0.0,
            self.config.lambda_overlap if self.config.use_complementarity else 0.0,
            multipliers,
            use_reliability=self.config.use_profiles,
            use_decay=self.config.use_decay,
        )
        skill_scores = self.catalog.score_all(observation, selected)
        evidence = np.zeros(users)
        weight_sum = 0.0
        for key, scores in skill_scores.items():
            weight = (
                self.profiles.reliability(
                    key, observation.regime(), apply_decay=self.config.use_decay
                )
                if self.config.use_profiles
                else 1.0
            )
            evidence += weight * scores
            weight_sum += weight
            if labels is not None:
                self.profiles.profiles[key].observe(observation.regime(), labels, scores)
        if weight_sum:
            evidence /= weight_sum
        evidence = self._propagate(observation.matrix, evidence)
        self.trust[:users] = np.clip(self.trust[:users] - self.config.trust_rate * evidence, 0, 1)
        # Current-round score supports an FPR-capped operating point; trust accumulates over rounds.
        anomaly = np.maximum(evidence, 1 - self.trust[:users])
        predictions = (anomaly > self.threshold).astype(np.int8)
        if self.config.use_decay:
            self.profiles.update_counters(selected)
        cost = sum(self.catalog[key].cost_ms * max(1, multipliers.get(key, 1)) for key in selected)
        return DefenseOutput(
            anomaly,
            predictions,
            selected,
            strategy.key,
            cost,
            {
                "reliability": {
                    key: self.profiles.reliability(key, observation.regime()) for key in selected
                }
            },
        )

    def observe_performance(self, f1: float) -> bool:
        self.f1_history.append(float(f1))
        window = self.config.window
        if len(self.f1_history) < 2 * window:
            return False
        previous = np.mean(self.f1_history[-2 * window : -window])
        current = np.mean(self.f1_history[-window:])
        if previous - current >= self.config.drift_threshold:
            self.profiles.refit(window)
            return True
        return False

    @staticmethod
    def _propagate(matrix: np.ndarray, evidence: np.ndarray, strength: float = 0.1) -> np.ndarray:
        similarity = matrix @ matrix.T
        np.fill_diagonal(similarity, 0)
        degree = similarity.sum(axis=1)
        propagated = np.divide(
            similarity @ evidence, degree, out=np.zeros_like(evidence), where=degree > 0
        )
        return np.clip((1 - strength) * evidence + strength * propagated, 0, 1)
