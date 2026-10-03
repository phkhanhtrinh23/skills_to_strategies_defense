from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from sps.types import VictimFamily


class BaseRecommender(ABC):
    family: VictimFamily

    def __init__(self, embedding_dim: int = 64, seed: int = 0, **_: object):
        self.embedding_dim = embedding_dim
        self.seed = seed
        self.matrix: np.ndarray | None = None
        self.user_embeddings: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None

    @abstractmethod
    def fit(self, matrix: np.ndarray) -> BaseRecommender: ...

    def scores(self) -> np.ndarray:
        if self.user_embeddings is None or self.item_embeddings is None:
            raise RuntimeError("fit must be called before scores")
        return self.user_embeddings @ self.item_embeddings.T

    def recommend(self, k: int = 50) -> np.ndarray:
        values = self.scores().copy()
        if self.matrix is not None:
            values[self.matrix > 0] = -np.inf
        k = min(k, values.shape[1])
        partition = np.argpartition(-values, k - 1, axis=1)[:, :k]
        ordered = np.take_along_axis(values, partition, axis=1)
        return np.take_along_axis(partition, np.argsort(-ordered, axis=1), axis=1)


class GMF(BaseRecommender):
    """Deterministic implicit matrix factorization used by the portable backend."""

    family = VictimFamily.MF

    def fit(self, matrix: np.ndarray) -> GMF:
        self.matrix = np.asarray(matrix, dtype=float)
        rank = max(1, min(self.embedding_dim, min(matrix.shape) - 1))
        model = TruncatedSVD(rank, random_state=self.seed)
        self.user_embeddings = model.fit_transform(self.matrix)
        self.item_embeddings = model.components_.T
        return self


def _normalized_bipartite(matrix: np.ndarray) -> sparse.csr_matrix:
    graph = sparse.csr_matrix(matrix)
    user_degree = np.maximum(1, np.asarray(graph.sum(axis=1)).ravel())
    item_degree = np.maximum(1, np.asarray(graph.sum(axis=0)).ravel())
    return sparse.diags(user_degree**-0.5) @ graph @ sparse.diags(item_degree**-0.5)


class LightGCN(BaseRecommender):
    family = VictimFamily.GCN

    def fit(self, matrix: np.ndarray) -> LightGCN:
        self.matrix = np.asarray(matrix, dtype=float)
        normalized = _normalized_bipartite(self.matrix)
        rank = max(1, min(self.embedding_dim, min(matrix.shape) - 1))
        svd = TruncatedSVD(rank, random_state=self.seed)
        user_zero = svd.fit_transform(normalized)
        item_zero = svd.components_.T
        # One graph-convolution layer, averaged with layer zero as in LightGCN.
        user_one = normalized @ item_zero
        item_one = normalized.T @ user_zero
        self.user_embeddings = np.asarray((user_zero + user_one) / 2)
        self.item_embeddings = np.asarray((item_zero + item_one) / 2)
        return self


class XSimGCL(LightGCN):
    family = VictimFamily.GCL

    def fit(self, matrix: np.ndarray) -> XSimGCL:
        super().fit(matrix)
        rng = np.random.default_rng(self.seed)
        assert self.user_embeddings is not None and self.item_embeddings is not None
        # Direction-normalized perturbation approximates the contrastive view.
        for embedding in (self.user_embeddings, self.item_embeddings):
            noise = rng.normal(size=embedding.shape)
            noise /= np.maximum(np.linalg.norm(noise, axis=1, keepdims=True), 1e-12)
            embedding += 0.05 * np.sign(embedding) * noise
        return self


def build_recommender(name: str, backend: str = "spectral", **kwargs: object) -> BaseRecommender:
    if backend == "torch":
        from .torch_models import TorchGMF, TorchLightGCN, TorchXSimGCL

        torch_models = {"gmf": TorchGMF, "lightgcn": TorchLightGCN, "xsimgcl": TorchXSimGCL}
        try:
            return torch_models[name.lower()](**kwargs)
        except KeyError as error:
            raise ValueError(
                f"unknown recommender {name!r}; choose from {sorted(torch_models)}"
            ) from error
    if backend != "spectral":
        raise ValueError("backend must be 'spectral' or 'torch'")
    models = {"gmf": GMF, "lightgcn": LightGCN, "xsimgcl": XSimGCL}
    try:
        return models[name.lower()](**kwargs)
    except KeyError as error:
        raise ValueError(f"unknown recommender {name!r}; choose from {sorted(models)}") from error
