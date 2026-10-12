from __future__ import annotations

import json
import os
from typing import Protocol

import numpy as np

from sps.defense.strategies import STRATEGIES, Strategy, TriggerThresholds, dispatch
from sps.types import RoundObservation


class Planner(Protocol):
    def choose(self, observation: RoundObservation) -> Strategy: ...


# Allow-listed strategies the Planner may return (S1-S5); SH is an end-of-round check.
ALLOWED = (
    "honeypot_trap",
    "reconnaissance_watch",
    "volley_containment",
    "stealth_reset_counter",
    "trust_decay_audit",
)


class DeterministicPlanner:
    """Exact first-match dispatch policy from the method specification."""

    def __init__(self, thresholds: TriggerThresholds | None = None):
        self.thresholds = thresholds or TriggerThresholds()
        self.last_valid = True

    def choose(self, observation: RoundObservation) -> Strategy:
        return dispatch(observation, self.thresholds)


class RandomStrategyPlanner:
    """Ablation: a uniformly random allow-listed strategy each round."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.last_valid = True

    def choose(self, observation: RoundObservation) -> Strategy:
        return STRATEGIES[str(self.rng.choice(ALLOWED))]


class OpenAICompatiblePlanner:
    """Optional one-call planner for OpenAI-compatible local or hosted endpoints.

    The model may select only a published strategy. Detector selection and budget
    validation remain deterministic, so malformed output cannot bypass policy.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        prompt_variant: str = "goal_focused",
        trace_style: str = "reflexion",
        thresholds: TriggerThresholds | None = None,
    ):
        try:
            from openai import OpenAI
        except ImportError as error:  # pragma: no cover
            raise ImportError("Install the LLM extra with `pip install -e '.[llm]'`.") from error
        self.model = model
        self.temperature = temperature
        self.prompt_variant = prompt_variant
        self.trace_style = trace_style
        self.thresholds = thresholds or TriggerThresholds()
        self.last_valid = True
        self.client = OpenAI(
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
        )

    def choose(self, observation: RoundObservation) -> Strategy:
        delta = observation.delta
        signals = {
            "round": observation.round_index,
            "progress": observation.round_index / max(1, observation.total_rounds),
            "new_interactions": int(delta.sum()),
            "focal_item_users": int(np.count_nonzero(delta[:, int(np.argmax(delta.sum(axis=0)))]))
            if delta.size and delta.sum() > 0
            else 0,
            "bridge_hits": int(delta[:, sorted(observation.bridge_items)].sum())
            if observation.bridge_items
            else 0,
            "decoy_hits": int(delta[:, sorted(observation.decoy_items)].sum())
            if observation.decoy_items
            else 0,
            "validator_delta": observation.validator_score - observation.previous_validator_score,
            "recent_volley": observation.recent_volley,
        }
        variant_instruction = {
            "goal_focused": "Prioritize minimizing successful shilling under the FPR cap.",
            "priority": "Select the earliest applicable high-priority strategy.",
            "calculation": "Compare cumulative reliability, cost, and observable signal strength.",
            "expert_role": "Reason as a recommender-system security analyst.",
        }.get(self.prompt_variant, "Apply the published SPS dispatch rules.")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=128,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"{variant_instruction} Trace style: {self.trace_style}. "
                            "Select exactly one SPS strategy using first-match priority: "
                            f"{', '.join(ALLOWED)}. Return JSON with key strategy."
                        ),
                    },
                    {"role": "user", "content": json.dumps(signals)},
                ],
            )
            content = response.choices[0].message.content or "{}"
            key = json.loads(content).get("strategy")
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            key = None
        # The Coordinator rejects malformed or out-of-library output and falls back to
        # first-match dispatch; the invalid-output rate is reported in RQ5.
        self.last_valid = key in ALLOWED
        return STRATEGIES[key] if self.last_valid else dispatch(observation, self.thresholds)
