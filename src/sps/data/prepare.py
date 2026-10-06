"""Convert official dataset releases into the interaction files the runner reads."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import scipy.io
import scipy.sparse


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    users: int
    items: int
    interactions: int


SOURCES: dict[str, Source] = {
    "ml-100k": Source(
        "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
        "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229",
        943,
        1_682,
        100_000,
    ),
    "ml-1m": Source(
        "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
        6_040,
        3_706,
        1_000_209,
    ),
    "douban": Source(
        "http://shichuan.org/dataset/Semantic_Path.zip",
        "eed869b1ebf16d9d3178a3885a3e056d51d4839292114a84edc8fbd6f791259d",
        13_367,
        12_677,
        1_068_278,
    ),
}

COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def _member(archive: zipfile.ZipFile, suffix: str) -> str:
    names = [
        name
        for name in archive.namelist()
        if name.endswith(suffix) and not name.startswith("__MACOSX/")
    ]
    if len(names) != 1:
        raise ValueError(f"expected one {suffix!r} in archive, found {names}")
    return names[0]


def read_ml100k(archive: zipfile.ZipFile) -> pd.DataFrame:
    """Read ``u.data``: tab-separated user, item, rating, timestamp without a header."""
    with archive.open(_member(archive, "/u.data")) as handle:
        return pd.read_csv(handle, sep="\t", names=COLUMNS)


def read_ml1m(archive: zipfile.ZipFile) -> pd.DataFrame:
    """Read ``ratings.dat``: ``::``-separated user, item, rating, timestamp."""
    with archive.open(_member(archive, "/ratings.dat")) as handle:
        lines = pd.read_csv(handle, sep="\t", header=None, names=["line"])["line"]
    return lines.str.split("::", expand=True).set_axis(COLUMNS, axis=1).astype("int64")


def read_douban(archive: zipfile.ZipFile) -> pd.DataFrame:
    """Read the user-movie rating relation from the HIN ``douban.mat`` release.

    The file stores entity ID lists and sparse relation matrices; relation 0 is
    the user x movie rating matrix. The release has no timestamps.
    """
    payload = scipy.io.loadmat(io.BytesIO(archive.read(_member(archive, "/douban.mat"))))
    names = [str(name[0]) for name in payload["entityName"][0]]
    if names[:2] != ["user", "movie"]:
        raise ValueError(f"unexpected Douban entity order: {names}")
    user_ids = [str(value[0]) for value in payload["entity"][0][0].ravel()]
    item_ids = [str(value[0]) for value in payload["entity"][0][1].ravel()]
    ratings = scipy.sparse.coo_array(payload["relation"][0][0])
    frame = pd.DataFrame(
        {
            "user_id": [user_ids[row] for row in ratings.row],
            "item_id": [item_ids[col] for col in ratings.col],
            "rating": ratings.data.astype("int64"),
        }
    )
    return frame.sort_values(["user_id", "item_id"], ignore_index=True)


READERS: dict[str, Callable[[zipfile.ZipFile], pd.DataFrame]] = {
    "ml-100k": read_ml100k,
    "ml-1m": read_ml1m,
    "douban": read_douban,
}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_dataset(
    dataset: str, archive: str | Path, root: str | Path = "data/raw", *, verify: bool = True
) -> Path:
    """Write ``<root>/<dataset>/interactions.tsv`` and ``stats.json`` from an archive.

    With ``verify`` the archive checksum and the user/item/interaction counts must
    match the published release, so every run starts from the same data.
    """
    if dataset not in READERS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(READERS)}")
    source = SOURCES[dataset]
    digest = sha256(archive)
    if verify and digest != source.sha256:
        raise ValueError(f"{archive}: sha256 {digest} does not match {source.sha256}")
    with zipfile.ZipFile(archive) as handle:
        frame = READERS[dataset](handle)
    stats = {
        "dataset": dataset,
        "users": int(frame["user_id"].nunique()),
        "items": int(frame["item_id"].nunique()),
        "interactions": len(frame),
        "has_timestamps": "timestamp" in frame,
        "source_url": source.url,
        "source_sha256": digest,
    }
    expected = (source.users, source.items, source.interactions)
    found = (stats["users"], stats["items"], stats["interactions"])
    if verify and found != expected:
        raise ValueError(f"{dataset}: (users, items, interactions) {found} != {expected}")
    destination = Path(root) / dataset
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "interactions.tsv", sep="\t", index=False)
    (destination / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return destination / "interactions.tsv"
