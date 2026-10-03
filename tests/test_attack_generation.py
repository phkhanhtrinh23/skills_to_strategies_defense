import numpy as np

from sps.attacks import AdaptiveShillingAttack
from sps.data import make_synthetic


def test_attack_obeys_profile_budget_and_includes_target():
    clean = make_synthetic(20, 30, 0.1, seed=8).matrix
    attack = AdaptiveShillingAttack(profile_budget=8, seed=8)
    batch = attack.generate(clean, [0], fake_users=7)
    assert batch.profiles.shape == (7, 30)
    assert np.all(batch.profiles.sum(axis=1) <= 8)
    assert np.all(batch.profiles[:, 0] == 1)
    assert len(batch.attack_types) == 7
