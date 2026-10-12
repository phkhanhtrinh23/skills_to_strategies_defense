"""Checks that the implementation follows the definitions in the paper and supplement."""

import inspect

import numpy as np
import pytest

from sps.data.splits import item_quartiles, run_manifest, target_splits
from sps.defense.feedback import RoundLabels, proxy_f1
from sps.defense.framework import SPSConfig, SPSDefense
from sps.defense.profiles import ProfileStore, estimate_decay_rate
from sps.defense.skills import SkillCatalog, _scale, rating_extremity, rdma_wdma
from sps.defense.strategies import STRATEGIES, charge, skill_multipliers
from sps.metrics import paired_bootstrap
from sps.types import PlatformFeedback, Regime, RoundObservation, VictimFamily


def _observation(matrix, previous=None, decoys=frozenset(), **kwargs):
    previous = np.zeros_like(matrix) if previous is None else previous
    return RoundObservation(
        matrix, previous, None, set(), set(), set(decoys), 1, 10, VictimFamily.GCN, **kwargs
    )


def test_template_maxima_match_app_b():
    costs = SkillCatalog().costs()
    maxima = {
        key: round(sum(charge(costs[k], skill_multipliers(s)[k]) for k in s.candidates), 1)
        for key, s in STRATEGIES.items()
    }
    assert maxima == {
        "honeypot_trap": 0.3,
        "reconnaissance_watch": 3.2,
        "volley_containment": 38.4,
        "stealth_reset_counter": 30.6,
        "trust_decay_audit": 41.6,
    }
    assert all(len(strategy.roles) == 6 for strategy in STRATEGIES.values())


def test_rating_extremity_uses_standardized_log_degree():
    matrix = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=float)
    degree = matrix.sum(axis=0)
    z = (np.log(degree) - np.log(degree).mean()) / np.log(degree).std()
    expected = (matrix @ np.abs(z)) / matrix.sum(axis=1)
    assert np.allclose(rating_extremity(_observation(matrix)), expected)


def test_rdma_wdma_is_the_larger_batch_cdf():
    matrix = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 0, 1]], dtype=float)
    raw = rdma_wdma(_observation(matrix))
    assert raw.shape == (4,)
    assert ((0 < raw) & (raw <= 1)).all()
    assert raw.max() == 1.0


def test_robust_scaling_keeps_a_rare_signal():
    values = np.zeros(100)
    values[:2] = 3.0  # two users above q.95 = q.05 = 0
    scaled = _scale(values)
    assert scaled[:2].tolist() == [1.0, 1.0] and scaled[2:].max() == 0.0
    assert _scale(np.ones(10)).max() == 0.0


def test_decay_multiplies_reliability_including_the_sh_intercept():
    store = ProfileStore(["k1"])
    profile = store.profiles["k1"]
    regime = Regime(2, 0.05, VictimFamily.GCN, 30, 0.4)
    base = profile.predicted_auc(regime)
    profile.intercept = -0.05
    profile.counter = 3
    expected = (base - 0.05) * (1 - profile.decay_rate) ** 3
    assert profile.reliability(regime) == pytest.approx(expected)


def test_decay_rate_is_recovered_from_a_geometric_trajectory():
    rho = 0.04
    pairs = [(beta, (1 - rho) ** beta) for beta in range(1, 30)]
    assert estimate_decay_rate(pairs) == pytest.approx(rho)
    assert estimate_decay_rate([(beta, 1.0 + 0.01 * beta) for beta in range(1, 5)]) == 0.0


def _labels(audited, positive, hits, recalled):
    return RoundLabels(audited, positive, np.arange(hits), recalled, np.zeros(0), np.zeros(0))


def test_proxy_f1_follows_eq_proxy_f1():
    window = [_labels(4, 2, 2, 1), _labels(2, 1, 2, 2)]
    precision, recall = 3 / 6, 3 / 4
    assert proxy_f1(window, True) == pytest.approx(2 * precision * recall / (precision + recall))
    assert proxy_f1(window, False) == pytest.approx(recall)
    assert proxy_f1([_labels(4, 2, 0, 0)], True) is None
    assert proxy_f1([_labels(0, 0, 2, 1)], True) is None


def test_defender_never_receives_ground_truth():
    assert list(inspect.signature(SPSDefense.run_round).parameters) == ["self", "observation"]


def test_skeptical_hold_fires_on_an_observable_proxy_drop():
    users, items = 12, 6
    defense = SPSDefense(SPSConfig(window=2, drift_threshold=0.05, audit_fraction=0.5))
    defense.threshold = -1.0  # flag everyone, so the proxy recall is 1 throughout
    matrix = np.zeros((users, items))
    matrix[:, 1:] = (np.arange(users)[:, None] + np.arange(items - 1)) % 3 == 0
    fired = []
    for round_index in range(1, 5):
        current = matrix.copy()
        current[round_index, 0] = 1  # a new user hits decoy item 0 each round
        observation = _observation(
            current, matrix, decoys={0}, metadata={"pre_episode_users": users}
        )
        defense.run_round(observation)
        confirmed = round_index <= 2  # audits confirm attackers, then stop confirming
        feedback = PlatformFeedback(np.array([0, 5]), np.array([confirmed, confirmed]))
        fired.append(defense.observe_feedback(observation, feedback))
        matrix = current
    assert fired == [False, False, False, True]
    assert all(profile.counter == 0 for profile in defense.profiles.profiles.values())


def test_target_splits_are_disjoint_and_follow_eligibility():
    rng = np.random.default_rng(0)
    matrix = (rng.random((400, 300)) < rng.random(300) * 0.2).astype(float)
    ids = [f"i{index}" for index in range(300)]
    splits = target_splits("toy", matrix, ids)
    assert splits == target_splits("toy", matrix, ids)
    assert [len(splits[name]) for name in ("calibration", "validation", "test")] == [36, 12, 12]
    assert len(splits["evaluation"]) == 5
    chosen = [item for name in splits for item in splits[name]]
    assert len(chosen) == len(set(chosen))
    degree = matrix.sum(axis=0)
    top = set(np.argsort(-degree, kind="stable")[:50].tolist())
    for item in chosen:
        index = ids.index(item)
        assert index not in top and degree[index] >= 5
    quartiles = item_quartiles(matrix)
    calibration = [ids.index(item) for item in splits["calibration"]]
    assert {int(quartiles[i]) for i in calibration} <= {1, 2, 3, 4}
    manifest = run_manifest({"toy": splits}, 100, ["gmf", "lightgcn"], {"movielens": [10, 30]})
    assert [len(manifest[name]) for name in ("calibration", "validation", "test")] == [60, 20, 20]
    assert manifest["validation"][0]["seed"] == 200000
    assert {run["target"] for run in manifest["test"]} <= set(splits["test"])


def test_greedy_retrieval_never_beats_the_enumerated_optimum():
    catalog = SkillCatalog()
    store = ProfileStore(catalog.keys())
    strategy = STRATEGIES["trust_decay_audit"]
    regime = Regime(3, 0.05, VictimFamily.GCN, 30, 0.4)
    multipliers = skill_multipliers(strategy)
    selected = store.select(
        list(strategy.candidates), regime, catalog.costs(), 20, 0.004, 0.08, multipliers
    )
    diagnostics = store.surrogate_diagnostics(
        list(strategy.candidates), selected, regime, catalog.costs(), 20, 0.004, 0.08, multipliers
    )
    assert diagnostics["greedy_value"] <= diagnostics["optimal_value"] + 1e-9


def test_paired_bootstrap_detects_a_consistent_gain():
    result = paired_bootstrap([0.8, 0.82, 0.79, 0.81] * 5, [0.7, 0.71, 0.69, 0.72] * 5)
    assert result["diff"] == pytest.approx(0.1, abs=0.01)
    assert result["low"] > 0 and result["p"] == 0.0
