import numpy as np

from sps.defense.profiles import ProfileStore
from sps.types import Regime, VictimFamily


def test_profile_state_round_trips_as_portable_json(tmp_path):
    store = ProfileStore(["k1", "k2"])
    store.complementarity = np.asarray([[1.0, 0.25], [0.25, 1.0]])
    store.update_counters(["k1"])
    destination = tmp_path / "profiles.json"
    store.save(destination)
    restored = ProfileStore.load(destination)
    regime = Regime(1, 0.1, VictimFamily.GCN, 20, 0.5)
    assert restored.correlation("k1", "k2") == 0.25
    assert restored.reliability("k1", regime) == store.reliability("k1", regime)
