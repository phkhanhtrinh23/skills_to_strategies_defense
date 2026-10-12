from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

from sps.types import RoundObservation


def _scale(values: np.ndarray) -> np.ndarray:
    """Robust batch scaling clip((raw - q.05) / (q.95 - q.05), 0, 1) of App. A.

    A constant vector maps to zero. When fewer than 5% of users carry a signal,
    q.95 equals q.05 and the paper's formula is undefined; the batch maximum then
    replaces q.95 so a rare signal (e.g. a small fake cohort) is not erased.
    """
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if len(values) < 2:
        return np.zeros_like(values)
    low, high = np.quantile(values, [0.05, 0.95])
    if high <= low:
        high = values.max()
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1)


def _support(matrix: np.ndarray) -> np.ndarray:
    return matrix.sum(axis=1)


def _profile_mean(matrix: np.ndarray, item_values: np.ndarray) -> np.ndarray:
    """Mean of an item statistic over each user's profile; empty profiles score zero."""
    support = _support(matrix)
    return np.divide(matrix @ item_values, support, out=np.zeros(len(matrix)), where=support > 0)


def _jaccard_rows(matrix: np.ndarray) -> np.ndarray:
    binary = matrix.astype(bool).astype(float)
    intersection = binary @ binary.T
    size = binary.sum(axis=1)
    union = size[:, None] + size[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


@dataclass(frozen=True)
class Skill:
    key: str
    name: str
    family: str
    cost_ms: float
    scorer: Callable[[RoundObservation], np.ndarray]
    binary: bool = False

    def score(self, observation: RoundObservation) -> np.ndarray:
        """Return s_k(u, t): the raw statistic after robust batch scaling (binary skills kept)."""
        result = np.asarray(self.scorer(observation), dtype=float)
        if result.shape != (observation.matrix.shape[0],):
            raise ValueError(f"{self.key} returned invalid shape {result.shape}")
        if self.binary:
            return np.clip(np.nan_to_num(result), 0, 1)
        return _scale(result)


def rating_extremity(obs: RoundObservation) -> np.ndarray:
    """k1: mean |z_i| over the profile, z_i the standardized log item degree."""
    degree = obs.matrix.sum(axis=0)
    observed = degree > 0
    z = np.zeros_like(degree, dtype=float)
    if observed.sum() > 1:
        log_degree = np.log(degree[observed])
        spread = log_degree.std()
        if spread > 0:
            z[observed] = (log_degree - log_degree.mean()) / spread
    return _profile_mean(obs.matrix, np.abs(z))


def target_lock_in(obs: RoundObservation) -> np.ndarray:
    """k2: share of the profile on the top-5 items by degree increment in the new chunk."""
    increment = obs.delta.sum(axis=0)
    touched = np.flatnonzero(increment)
    if not touched.size:
        return np.zeros(obs.matrix.shape[0])
    focal = touched[np.argsort(-increment[touched], kind="stable")[:5]]
    support = _support(obs.matrix)
    return np.divide(
        obs.matrix[:, focal].sum(axis=1),
        np.minimum(support, 5),
        out=np.zeros(len(support)),
        where=support > 0,
    )


def rdma_wdma(obs: RoundObservation) -> np.ndarray:
    """k3: max of the batch CDFs of RDMA and WDMA with the item interaction rate as mean."""
    degree = obs.matrix.sum(axis=0)
    rate = degree / max(1, obs.matrix.shape[0])
    safe = np.maximum(degree, 1)
    rdma = _profile_mean(obs.matrix, (1 - rate) / safe)
    wdma = _profile_mean(obs.matrix, (1 - rate) / safe**2)
    users = len(rdma)
    return np.maximum(rankdata(rdma, "max") / users, rankdata(wdma, "max") / users)


def corating_clique(obs: RoundObservation) -> np.ndarray:
    """k4: mean of the five largest Jaccard similarities to other users."""
    similarity = _jaccard_rows(obs.matrix)
    np.fill_diagonal(similarity, 0)
    neighbours = min(5, max(1, len(similarity) - 1))
    return np.sort(similarity, axis=1)[:, -neighbours:].mean(axis=1)


def bridge_cooccurrence(obs: RoundObservation) -> np.ndarray:
    """k5: number of monitored bridge items in the profile."""
    if not obs.bridge_items:
        return np.zeros(obs.matrix.shape[0])
    return obs.matrix[:, sorted(obs.bridge_items)].sum(axis=1)


def time_burst(obs: RoundObservation) -> np.ndarray:
    """k6: events divided by observed span, in units of the .90-.95 timestamp quantile gap."""
    if obs.timestamps is None:
        return obs.delta.sum(axis=1)
    result = np.zeros(obs.matrix.shape[0])
    active = obs.timestamps[obs.timestamps > 0]
    if not len(active):
        return result
    window = max(1, int(np.quantile(active, 0.95) - np.quantile(active, 0.90)))
    for user, row in enumerate(obs.timestamps):
        times = row[row > 0]
        if len(times) > 1:
            result[user] = len(times) / max(1, (times.max() - times.min()) / window)
    return result


def sequence_perplexity(obs: RoundObservation) -> np.ndarray:
    """k7: mean unigram surprisal -log[(n_i + 1) / sum_j (n_j + 1)] over the profile."""
    popularity = obs.matrix.sum(axis=0) + 1
    surprisal = -np.log(popularity / popularity.sum())
    return _profile_mean(obs.matrix, surprisal)


def diversity_drop(obs: RoundObservation) -> np.ndarray:
    """k8: one minus the normalized entropy of the profile over popularity deciles."""
    # Intra-profile concentration in popularity deciles is a data-only DDSP proxy.
    popularity = obs.matrix.sum(axis=0)
    bins = np.digitize(popularity, np.quantile(popularity, np.linspace(0, 1, 11)[1:-1]))
    result = np.zeros(obs.matrix.shape[0])
    for user, row in enumerate(obs.matrix):
        selected = bins[row > 0]
        if len(selected):
            counts = np.bincount(selected, minlength=10) / len(selected)
            entropy = -(counts[counts > 0] * np.log(counts[counts > 0])).sum() / np.log(10)
            result[user] = 1 - entropy
    return result


def trajectory_anomaly(obs: RoundObservation) -> np.ndarray:
    """k9: sd + |mean| of item-degree steps in timestamp order; profiles under 3 score zero."""
    if obs.timestamps is None:
        return np.zeros(obs.matrix.shape[0])
    popularity = obs.matrix.sum(axis=0)
    result = np.zeros(obs.matrix.shape[0])
    for user, row in enumerate(obs.timestamps):
        sequence = np.flatnonzero(row)
        if len(sequence) > 2:
            sequence = sequence[np.argsort(row[sequence])]
            path = np.diff(popularity[sequence])
            result[user] = np.std(path) + abs(np.mean(path))
    return result


def embedding_density(obs: RoundObservation) -> np.ndarray:
    """k10: negated mean distance to five neighbours in rank-8 SVD space (dense = suspicious)."""
    matrix = obs.matrix.astype(float)
    if min(matrix.shape) < 3:
        return np.zeros(matrix.shape[0])
    rank = min(8, min(matrix.shape) - 1)
    u, singular, _ = svds(sparse.csr_matrix(matrix), k=rank)
    embedding = u * singular
    neighbours = min(6, len(matrix))
    distances, _ = NearestNeighbors(n_neighbors=neighbours).fit(embedding).kneighbors(embedding)
    return -distances[:, 1:].mean(axis=1)


def reconstruction_error(obs: RoundObservation) -> np.ndarray:
    """k11: mean squared residual of the rank-8 SVD reconstruction."""
    matrix = obs.matrix.astype(float)
    if min(matrix.shape) < 3:
        return np.zeros(matrix.shape[0])
    rank = min(8, min(matrix.shape) - 1)
    u, singular, vt = svds(sparse.csr_matrix(matrix), k=rank)
    reconstructed = (u * singular) @ vt
    return np.mean((matrix - reconstructed) ** 2, axis=1)


def decoy_engagement(obs: RoundObservation) -> np.ndarray:
    """k12: indicator that the profile touches a platform decoy item."""
    if not obs.decoy_items:
        return np.zeros(obs.matrix.shape[0])
    return np.clip(obs.matrix[:, sorted(obs.decoy_items)].sum(axis=1), 0, 1)


class SkillCatalog:
    def __init__(self):
        specifications = [
            ("k1", "rating_extremity", "profile", 0.4, rating_extremity),
            ("k2", "target_lock_in", "profile", 0.5, target_lock_in),
            ("k3", "profile_rdma_wdma", "profile", 0.6, rdma_wdma),
            ("k4", "corating_clique", "group", 4.2, corating_clique),
            ("k5", "bridge_cooccurrence", "group", 1.1, bridge_cooccurrence),
            ("k6", "time_burst", "group", 0.7, time_burst),
            ("k7", "sequence_perplexity", "sequence", 6.8, sequence_perplexity),
            ("k8", "diversity_drop", "sequence", 3.4, diversity_drop),
            ("k9", "trajectory_anomaly", "sequence", 5.1, trajectory_anomaly),
            ("k10", "embedding_density", "embedding", 7.7, embedding_density),
            ("k11", "reconstruction_error", "embedding", 9.3, reconstruction_error),
            ("k12", "decoy_engagement", "active", 0.3, decoy_engagement),
        ]
        self.skills = {
            key: Skill(key, name, family, cost, scorer, binary=key == "k12")
            for key, name, family, cost, scorer in specifications
        }
        self.cards = {
            "k1": ("strong", "mid", "strong", "strong", "strong"),
            "k2": ("strong", "mid", "strong", "strong", "strong"),
            "k3": ("strong", "mid", "strong", "strong", "strong"),
            "k4": ("strong", "strong", "mid", "strong", "mid"),
            "k5": ("strong", "strong", "strong", "mid", "strong"),
            "k6": ("strong", "mid", "strong", "strong", "strong"),
            "k7": ("strong", "strong", "mid", "mid", "mid"),
            "k8": ("strong", "mid", "strong", "mid", "mid"),
            "k9": ("mid", "mid", "mid", "weak", "mid"),
            "k10": ("strong", "mid", "mid", "mid", "mid"),
            "k11": ("strong", "mid", "mid", "mid", "weak"),
            "k12": ("strong", "mid", "strong", "strong", "strong"),
        }

    def __getitem__(self, key: str) -> Skill:
        return self.skills[key]

    def __iter__(self):
        return iter(self.skills)

    def keys(self) -> list[str]:
        return list(self.skills)

    def score_all(
        self, observation: RoundObservation, keys: list[str] | None = None
    ) -> dict[str, np.ndarray]:
        return {key: self.skills[key].score(observation) for key in (keys or self.keys())}

    def costs(self) -> dict[str, float]:
        return {key: skill.cost_ms for key, skill in self.skills.items()}
