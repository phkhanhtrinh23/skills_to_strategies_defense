import numpy as np

from sps.data import make_synthetic
from sps.defense.skills import SkillCatalog
from sps.types import RoundObservation, VictimFamily


def test_all_twelve_skills_return_bounded_user_scores():
    data = make_synthetic(30, 24, 0.12, seed=3)
    observation = RoundObservation(
        data.matrix,
        np.zeros_like(data.matrix),
        data.timestamps,
        {2},
        {3, 4},
        {0},
        1,
        5,
        VictimFamily.GCN,
    )
    scores = SkillCatalog().score_all(observation)
    assert list(scores) == [f"k{i}" for i in range(1, 13)]
    for values in scores.values():
        assert values.shape == (30,)
        assert np.isfinite(values).all()
        assert ((0 <= values) & (values <= 1)).all()
