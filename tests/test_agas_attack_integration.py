import numpy as np
import pandas as pd
import pytest

pytest.importorskip("agas", reason="optional AGAS test implementation is not installed")

from sps.attacks import run_agas_against_sps
from sps.data import make_synthetic
from sps.defense.framework import SPSConfig, SPSDefense
from sps.metrics import detection_metrics


def test_agas_attack_trace_runs_through_sps_defense():
    data = make_synthetic(users=24, items=30, density=0.12, seed=19)
    interactions = []
    for user, item in np.argwhere(data.matrix > 0):
        interactions.append({"user_id": str(user), "item_id": str(item), "rating": 5.0})
    items = pd.DataFrame(
        {
            "item_id": [str(item) for item in range(data.matrix.shape[1])],
            "genres": ["Horror" if item < 6 else "Drama" for item in range(data.matrix.shape[1])],
        }
    )
    trace = run_agas_against_sps(
        pd.DataFrame(interactions), items, target_item_id="0", rounds=3, workers=6, seed=19
    )
    assert len(trace.observations) == 3
    assert any(
        report["actions"] for step in trace.attack_result.history for report in step["reports"]
    )

    defense = SPSDefense(SPSConfig(budget_ms=80, fpr_cap=0.10))
    defense.calibrate([trace.observations[0]], [trace.labels[0]])
    # Labels are evaluation-only: the defender never receives them.
    outputs = [defense.run_round(observation) for observation in trace.observations]
    assert all(output.cost_ms <= 80 for output in outputs)
    final = detection_metrics(trace.labels[-1], outputs[-1].predictions, outputs[-1].scores)
    assert 0.0 <= final["f1"] <= 1.0
    assert trace.observations[-1].metadata["source"] == "agas"
