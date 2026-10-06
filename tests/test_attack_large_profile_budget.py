from sps.attacks import AdaptiveShillingAttack
from sps.data import make_synthetic


def test_attack_caps_large_profile_budget_to_available_items():
    clean = make_synthetic(20, 30, 0.1, seed=31).matrix
    attack = AdaptiveShillingAttack(profile_budget=100, seed=31, allowed_types=("probe",))
    batch = attack.generate(clean, [0], fake_users=5, decoy_items={1, 2}, bridge_items={3, 4})
    assert batch.profiles.shape == (5, 30)
    assert (batch.profiles.sum(axis=1) <= 26).all()
