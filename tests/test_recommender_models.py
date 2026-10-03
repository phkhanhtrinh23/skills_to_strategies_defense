import pytest

from sps.data import make_synthetic
from sps.recommenders import build_recommender


@pytest.mark.parametrize("name", ["gmf", "lightgcn", "xsimgcl"])
def test_recommender_ranks_only_unseen_items(name):
    matrix = make_synthetic(25, 20, 0.12, seed=5).matrix
    model = build_recommender(name, embedding_dim=6, seed=5).fit(matrix)
    recommendations = model.recommend(5)
    assert recommendations.shape == (25, 5)
    for user, row in enumerate(recommendations):
        assert not matrix[user, row].any()
