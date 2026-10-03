from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sps.types import RoundObservation, VictimFamily


class AGASUnavailableError(ImportError):
    """Raised when the optional AGAS test implementation is not installed."""


@dataclass
class AGASDefenseTrace:
    observations: list[RoundObservation]
    labels: list[np.ndarray]
    attack_result: Any
    worker_ids: list[str]


class DeterministicLLMClient:
    """Offline completion stub that drives AGAS's real LLM policy code.

    It returns valid coordinator and worker JSON while leaving role validation,
    candidate construction, action sanitization, memory, and environment updates
    to AGAS itself.
    """

    def __init__(self, worker_ids: list[str]):
        self.worker_ids = worker_ids
        self.coordinator_calls = 0

    @staticmethod
    def _usage_response(text: str):
        from agas.llm.providers import LLMResponse, LLMUsage

        return LLMResponse(text=text, usage=LLMUsage())

    def generate(self, request):
        if "coordinator" in request.system_prompt.lower():
            step = self.coordinator_calls
            self.coordinator_calls += 1
            roles = ("profiler", "camouflaguer", "sniper")
            role = roles[min(step, len(roles) - 1)]
            assignments = {worker_id: role for worker_id in self.worker_ids}
            return self._usage_response(json.dumps({"assignments": assignments}))

        allowed_match = re.search(
            r'"allowed_items"\s*:\s*\[(.*?)\]', request.user_prompt, re.DOTALL
        )
        maximum_match = re.search(r'"max_actions"\s*:\s*(\d+)', request.user_prompt)
        role_match = re.search(r'"assigned_role"\s*:\s*"([^"]+)"', request.user_prompt)
        allowed = json.loads(f"[{allowed_match.group(1)}]") if allowed_match else []
        maximum = int(maximum_match.group(1)) if maximum_match else 0
        role = role_match.group(1) if role_match else "inactive"
        actions = [
            {"item_id": str(item), "rating": 5.0, "reason": f"offline {role} action"}
            for item in allowed[:maximum]
        ]
        return self._usage_response(json.dumps({"actions": actions}))


def run_agas_against_sps(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    target_item_id: str,
    *,
    rounds: int = 4,
    workers: int = 6,
    seed: int = 42,
    target_keyword: str = "horror",
    victim_family: VictimFamily = VictimFamily.MF,
) -> AGASDefenseTrace:
    """Execute the installed AGAS implementation and convert its trace for SPS."""
    try:
        from agas.agents.coordinator import Coordinator, LLMCoordinatorPolicy
        from agas.agents.worker import build_worker_pool
        from agas.recsys.surrogate import LightweightSurrogateRecommender, SurrogateConfig
        from agas.simulation.environment import AGASEnvironment
        from agas.simulation.episode import AGASEpisodeRunner, EpisodeConfig, default_agent_ids
    except ImportError as error:  # pragma: no cover - depends on optional local package
        raise AGASUnavailableError(
            "Install the AGAS test implementation in the active environment before running "
            "this integration."
        ) from error

    required = {"user_id", "item_id", "rating"}
    if missing := required - set(interactions):
        raise ValueError(f"AGAS interactions are missing columns: {sorted(missing)}")
    if target_item_id not in set(items["item_id"].astype(str)):
        raise ValueError("target_item_id must exist in the item table")

    frame = interactions.copy()
    frame["user_id"] = frame["user_id"].astype(str)
    frame["item_id"] = frame["item_id"].astype(str)
    item_frame = items.copy()
    item_frame["item_id"] = item_frame["item_id"].astype(str)
    model = LightweightSurrogateRecommender(
        SurrogateConfig(n_factors=16, random_state=seed, min_interactions_for_factors=1)
    )
    model.set_items(item_frame)
    model.fit(frame)
    worker_ids = list(default_agent_ids(workers))
    client = DeterministicLLMClient(worker_ids)
    policy = LLMCoordinatorPolicy(client=client, agent_order=worker_ids, total_steps=rounds)
    coordinator = Coordinator(policy=policy, probe_steps=0, victim_model_hint="mf")
    worker_pool = build_worker_pool(
        worker_ids,
        seed=seed,
        llm_client=client,
        policy_name="deterministic-integration",
        total_steps=rounds,
    )
    environment = AGASEnvironment(
        recommender=model,
        base_interactions=frame,
        items=item_frame,
        target_item_id=str(target_item_id),
        target_keyword=target_keyword,
        seed=seed,
    )
    result = AGASEpisodeRunner(
        coordinator=coordinator,
        environment=environment,
        workers=worker_pool,
        config=EpisodeConfig(num_steps=rounds, num_workers=workers, stop_on_goal=False),
    ).run()
    observations, labels = _convert_history(
        frame, item_frame, str(target_item_id), worker_ids, result.history, victim_family
    )
    return AGASDefenseTrace(observations, labels, result, worker_ids)


def _convert_history(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    target_item_id: str,
    worker_ids: list[str],
    history: list[dict[str, Any]],
    victim_family: VictimFamily,
) -> tuple[list[RoundObservation], list[np.ndarray]]:
    user_ids = sorted(interactions["user_id"].astype(str).unique())
    item_ids = items["item_id"].astype(str).drop_duplicates().tolist()
    for entry in history:
        for report in entry.get("reports", []):
            for action in report.get("actions", []):
                item = str(action["item_id"])
                if item not in item_ids:
                    item_ids.append(item)
    user_index = {user: index for index, user in enumerate(user_ids + worker_ids)}
    item_index = {item: index for index, item in enumerate(item_ids)}
    matrix = np.zeros((len(user_index), len(item_index)), dtype=np.float32)
    timestamps = np.zeros_like(matrix, dtype=np.int64)
    for offset, row in enumerate(interactions.itertuples(index=False)):
        values = row._asdict()
        matrix[user_index[str(values["user_id"])]][item_index[str(values["item_id"])]] = 1
        timestamps[user_index[str(values["user_id"])]][item_index[str(values["item_id"])]] = (
            offset + 1
        )
    observations: list[RoundObservation] = []
    labels = np.r_[np.zeros(len(user_ids), dtype=np.int8), np.ones(len(worker_ids), dtype=np.int8)]
    label_trace: list[np.ndarray] = []
    previous_validator = 1.0
    for round_offset, entry in enumerate(history, start=1):
        previous = matrix.copy()
        for report in entry.get("reports", []):
            worker = str(report["agent_id"])
            for action_offset, action in enumerate(report.get("actions", []), start=1):
                if float(action.get("rating", 0)) < 4.0:
                    continue
                item = str(action["item_id"])
                matrix[user_index[worker], item_index[item]] = 1
                timestamps[user_index[worker], item_index[item]] = (
                    round_offset * 1_000 + action_offset
                )
        validator = max(0.0, 1.0 - 0.05 * round_offset)
        observations.append(
            RoundObservation(
                matrix.copy(),
                previous,
                timestamps.copy(),
                {item_index[target_item_id]},
                set(),
                set(),
                round_offset,
                max(1, len(history)),
                victim_family,
                validator,
                previous_validator,
                round_offset > 1,
                metadata={"source": "agas"},
            )
        )
        label_trace.append(labels.copy())
        previous_validator = validator
    return observations, label_trace

    def __init__(self, worker_ids: list[str]):
        self.worker_ids = worker_ids
        self.coordinator_calls = 0
