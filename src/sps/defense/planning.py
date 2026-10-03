from __future__ import annotations

import json
import os
from typing import Protocol

import numpy as np

from sps.defense.strategies import STRATEGIES, Strategy, dispatch
from sps.types import RoundObservation


class Planner(Protocol):
    def choose(self, observation: RoundObservation) -> Strategy: ...


class DeterministicPlanner:
    """Exact first-match dispatch policy from the method specification."""

    def choose(self, observation: RoundObservation) -> Strategy:
        return dispatch(observation)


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
    ):
        try:
            from openai import OpenAI
        except ImportError as error:  # pragma: no cover
            raise ImportError("Install the LLM extra with `pip install -e '.[llm]'`.") from error
        self.model = model
        self.temperature = temperature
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
            "target_users": int(
                np.count_nonzero(delta[:, sorted(observation.target_items)].sum(axis=1))
            )
            if observation.target_items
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
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Select exactly one SPS strategy using first-match priority: "
                        "honeypot_trap, reconnaissance_watch, volley_containment, "
                        "stealth_reset_counter, trust_decay_audit. Return JSON with key strategy."
                    ),
                },
                {"role": "user", "content": json.dumps(signals)},
            ],
        )
        content = response.choices[0].message.content or "{}"
        key = json.loads(content).get("strategy")
        if key not in STRATEGIES:
            raise ValueError(f"planner returned an unsupported strategy: {key!r}")
        return STRATEGIES[key]
