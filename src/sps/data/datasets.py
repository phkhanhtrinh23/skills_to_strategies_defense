from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class InteractionData:
    matrix: np.ndarray
    timestamps: np.ndarray
    user_ids: list[str]
    item_ids: list[str]

    def copy(self) -> InteractionData:
        return InteractionData(
            self.matrix.copy(), self.timestamps.copy(), self.user_ids.copy(), self.item_ids.copy()
        )


def make_synthetic(
    users: int = 80, items: int = 60, density: float = 0.08, seed: int = 7
) -> InteractionData:
    """Generate clustered implicit feedback with timestamps for tests and demos."""
    rng = np.random.default_rng(seed)
    user_group = rng.integers(0, 4, users)
    item_group = rng.integers(0, 4, items)
    affinity = (user_group[:, None] == item_group[None, :]).astype(float)
    probability = np.clip(density * (0.45 + 2.6 * affinity), 0, 0.8)
    matrix = (rng.random((users, items)) < probability).astype(np.float32)
    # Avoid empty users because sequence and recommendation metrics need support.
    for user in np.flatnonzero(matrix.sum(axis=1) == 0):
        matrix[user, rng.choice(items, size=2, replace=False)] = 1
    timestamps = np.zeros_like(matrix, dtype=np.int64)
    observed = np.argwhere(matrix > 0)
    timestamps[observed[:, 0], observed[:, 1]] = rng.integers(1, 1_000_000, len(observed))
    return InteractionData(
        matrix, timestamps, [str(i) for i in range(users)], [str(i) for i in range(items)]
    )


def load_interactions(
    path: str | Path,
    *,
    user_col: str = "user_id",
    item_col: str = "item_id",
    timestamp_col: str = "timestamp",
    sep: str | None = None,
) -> InteractionData:
    """Load CSV/TSV interactions and remap arbitrary IDs to dense indices."""
    source = Path(path)
    frame = pd.read_csv(
        source,
        sep=sep or ("\t" if source.suffix == ".tsv" else ","),
        dtype={user_col: str, item_col: str},
    )
    missing = {user_col, item_col} - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    user_values = frame[user_col].astype(str).to_numpy()
    item_values = frame[item_col].astype(str).to_numpy()
    users, user_rows = np.unique(user_values, return_inverse=True)
    items, item_cols = np.unique(item_values, return_inverse=True)
    matrix = np.zeros((len(users), len(items)), dtype=np.float32)
    timestamps = np.zeros_like(matrix, dtype=np.int64)
    matrix[user_rows, item_cols] = 1
    # Without a timestamp column, file order stands in for time.
    if timestamp_col in frame:
        times = frame[timestamp_col].to_numpy(dtype=np.int64)
    else:
        times = np.arange(1, len(frame) + 1, dtype=np.int64)
    timestamps[user_rows, item_cols] = times
    return InteractionData(matrix, timestamps, users.tolist(), items.tolist())


def split_leave_one_out(data: InteractionData) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the latest interaction per user without mutating the input."""
    train = data.matrix.copy()
    test = np.zeros_like(train)
    for user in range(train.shape[0]):
        seen = np.flatnonzero(train[user])
        if len(seen) < 2:
            continue
        latest = seen[np.argmax(data.timestamps[user, seen])]
        train[user, latest] = 0
        test[user, latest] = 1
    return train, test


def choose_targets(matrix: np.ndarray, count: int, seed: int, quartile: int = 1) -> list[int]:
    popularity = matrix.sum(axis=0)
    order = np.argsort(popularity)
    buckets = np.array_split(order, 4)
    candidates = buckets[min(3, max(0, quartile - 1))]
    rng = np.random.default_rng(seed)
    return rng.choice(candidates, min(count, len(candidates)), replace=False).astype(int).tolist()
