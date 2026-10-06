from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.neighbors import NearestNeighbors

from sps.types import RoundObservation


def _scale(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.quantile(values, [0.05, 0.95]) if len(values) > 1 else (0.0, 1.0)
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1)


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

    def score(self, observation: RoundObservation) -> np.ndarray:
        result = self.scorer(observation)
        if result.shape != (observation.matrix.shape[0],):
            raise ValueError(f"{self.key} returned invalid shape {result.shape}")
        return np.clip(np.nan_to_num(result), 0, 1)


def rating_extremity(obs: RoundObservation) -> np.ndarray:
    popularity = obs.matrix.mean(axis=0)
    centered = np.abs(popularity - np.median(popularity))
    support = np.maximum(obs.matrix.sum(axis=1), 1)
    return _scale((obs.matrix @ centered) / support)


def target_lock_in(obs: RoundObservation) -> np.ndarray:
    if not obs.target_items:
        return np.zeros(obs.matrix.shape[0])
    targets = np.asarray(sorted(obs.target_items))
    support = np.maximum(obs.matrix.sum(axis=1), 1)
    return np.clip(
        obs.matrix[:, targets].sum(axis=1) / np.minimum(support, max(1, len(targets))), 0, 1
    )


def rdma_wdma(obs: RoundObservation) -> np.ndarray:
    matrix = obs.matrix
    item_mean = matrix.mean(axis=0)
    popularity = np.maximum(matrix.sum(axis=0), 1)
    deviation = np.abs(matrix - item_mean) * matrix / popularity
    return _scale(deviation.sum(axis=1) / np.maximum(matrix.sum(axis=1), 1))


def corating_clique(obs: RoundObservation) -> np.ndarray:
    similarity = _jaccard_rows(obs.matrix)
    np.fill_diagonal(similarity, 0)
    neighbours = min(5, max(1, len(similarity) - 1))
    return _scale(np.sort(similarity, axis=1)[:, -neighbours:].mean(axis=1))


def bridge_cooccurrence(obs: RoundObservation) -> np.ndarray:
    if not obs.bridge_items:
        return np.zeros(obs.matrix.shape[0])
    bridge = np.asarray(sorted(obs.bridge_items))
    touched = obs.matrix[:, bridge].sum(axis=1)
    target = obs.matrix[:, sorted(obs.target_items)].sum(axis=1) if obs.target_items else 0
    return _scale(touched + target + np.asarray(touched > 0) * np.asarray(target > 0))


def time_burst(obs: RoundObservation) -> np.ndarray:
    if obs.timestamps is None:
        return _scale(obs.delta.sum(axis=1))
    result = np.zeros(obs.matrix.shape[0])
    active = obs.timestamps[obs.timestamps > 0]
    if not len(active):
        return result
    window = max(1, int(np.quantile(active, 0.95) - np.quantile(active, 0.90)))
    for user, row in enumerate(obs.timestamps):
        times = row[row > 0]
        if len(times) > 1:
            result[user] = len(times) / max(1, (times.max() - times.min()) / window)
    return _scale(result)


def sequence_perplexity(obs: RoundObservation) -> np.ndarray:
    if obs.timestamps is None:
        return np.zeros(obs.matrix.shape[0])
    popularity = obs.matrix.sum(axis=0) + 1
    probability = popularity / popularity.sum()
    result = np.zeros(obs.matrix.shape[0])
    for user, row in enumerate(obs.timestamps):
        sequence = np.flatnonzero(row)
        if len(sequence):
            result[user] = -np.log(probability[sequence]).mean()
    return _scale(result)


def diversity_drop(obs: RoundObservation) -> np.ndarray:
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
    return np.clip(result, 0, 1)


def trajectory_anomaly(obs: RoundObservation) -> np.ndarray:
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
    return _scale(result)


def embedding_density(obs: RoundObservation) -> np.ndarray:
    matrix = obs.matrix.astype(float)
    if min(matrix.shape) < 3:
        return np.zeros(matrix.shape[0])
    rank = min(8, min(matrix.shape) - 1)
    u, singular, _ = svds(sparse.csr_matrix(matrix), k=rank)
    embedding = u * singular
    neighbours = min(6, len(matrix))
    distances, _ = NearestNeighbors(n_neighbors=neighbours).fit(embedding).kneighbors(embedding)
    return 1 - _scale(distances[:, 1:].mean(axis=1))


def reconstruction_error(obs: RoundObservation) -> np.ndarray:
    matrix = obs.matrix.astype(float)
    if min(matrix.shape) < 3:
        return np.zeros(matrix.shape[0])
    rank = min(8, min(matrix.shape) - 1)
    u, singular, vt = svds(sparse.csr_matrix(matrix), k=rank)
    reconstructed = (u * singular) @ vt
    return _scale(np.mean((matrix - reconstructed) ** 2, axis=1))


def decoy_engagement(obs: RoundObservation) -> np.ndarray:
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
            key: Skill(key, name, family, cost, scorer)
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
