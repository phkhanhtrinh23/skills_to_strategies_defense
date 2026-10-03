from sps.defense.profiles import ProfileStore
from sps.defense.skills import SkillCatalog
from sps.types import Regime, VictimFamily


def test_selected_skills_respect_effective_worker_budget():
    catalog = SkillCatalog()
    profiles = ProfileStore(catalog.keys())
    regime = Regime(2, 0.05, VictimFamily.GCN, 30, 0.4)
    multipliers = {key: 3 for key in catalog}
    selected = profiles.select(
        catalog.keys(), regime, catalog.costs(), 20, 0.004, 0.08, multipliers
    )
    cost = sum(catalog[key].cost_ms * multipliers[key] for key in selected)
    assert cost <= 20
    assert selected


def test_repeated_skill_decays_and_recovers_when_rested():
    profiles = ProfileStore(["k1", "k2"])
    regime = Regime(1, 0.05, VictimFamily.MF, 30, 0.2)
    initial = profiles.reliability("k1", regime)
    profiles.update_counters(["k1"])
    assert profiles.reliability("k1", regime) < initial
    profiles.update_counters([])
    assert profiles.reliability("k1", regime) == initial
