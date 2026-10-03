import numpy as np

from sps.defense.strategies import dispatch
from sps.types import RoundObservation, VictimFamily


def _observation(delta: np.ndarray, **kwargs):
    previous = np.zeros_like(delta)
    return RoundObservation(delta, previous, None, {4}, {2}, {1}, 1, 5, VictimFamily.GCN, **kwargs)


def test_honeypot_has_first_match_priority():
    delta = np.zeros((5, 6))
    delta[:, 4] = 1
    delta[0, 1] = 1
    assert dispatch(_observation(delta)).key == "honeypot_trap"


def test_volley_and_default_dispatch():
    volley = np.zeros((5, 6))
    volley[:4, 4] = 1
    assert dispatch(_observation(volley)).key == "volley_containment"
    assert dispatch(_observation(np.zeros((5, 6)))).key == "trust_decay_audit"
