import io
import json
import zipfile

import numpy as np
import pytest
import scipy.io
import scipy.sparse

from sps.data import load_interactions
from sps.data.prepare import prepare_dataset


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def _douban_mat():
    entity_names = np.empty((1, 2), dtype=object)
    entity_names[0, 0], entity_names[0, 1] = np.array(["user"]), np.array(["movie"])
    entities = np.empty((1, 2), dtype=object)
    entities[0, 0] = np.array([["u2"], ["0123"]], dtype=object)
    entities[0, 1] = np.array([["m1"], ["m2"], ["m3"]], dtype=object)
    relations = np.empty((1, 1), dtype=object)
    relations[0, 0] = scipy.sparse.csc_matrix(np.array([[5.0, 0, 3], [0, 4, 0]]))
    buffer = io.BytesIO()
    scipy.io.savemat(
        buffer, {"entityName": entity_names, "entity": entities, "relation": relations}
    )
    return buffer.getvalue()


def test_movielens_100k_and_1m_archives_become_loadable_interactions(tmp_path):
    ml100k = _zip(
        tmp_path / "a.zip", {"ml-100k/u.data": "1\t10\t4\t50\n2\t10\t3\t40\n1\t11\t5\t60\n"}
    )
    ml1m = _zip(
        tmp_path / "b.zip", {"ml-1m/ratings.dat": "1::10::4::50\n2::10::3::40\n1::11::5::60\n"}
    )
    for dataset, archive in (("ml-100k", ml100k), ("ml-1m", ml1m)):
        output = prepare_dataset(dataset, archive, tmp_path / "raw", verify=False)
        data = load_interactions(output)
        assert data.user_ids == ["1", "2"] and data.item_ids == ["10", "11"]
        assert data.matrix.tolist() == [[1, 1], [1, 0]]
        assert data.timestamps.tolist() == [[50, 60], [40, 0]]
        stats = json.loads((output.parent / "stats.json").read_text())
        assert (stats["users"], stats["items"], stats["interactions"]) == (2, 2, 3)


def test_douban_mat_keeps_string_ids_and_has_no_timestamps(tmp_path):
    archive = _zip(tmp_path / "d.zip", {"Semantic Path/douban.mat": _douban_mat()})
    output = prepare_dataset("douban", archive, tmp_path / "raw", verify=False)
    assert output.read_text().splitlines()[0] == "user_id\titem_id\trating"
    data = load_interactions(output)
    assert data.user_ids == ["0123", "u2"]
    assert data.matrix.tolist() == [[0, 1, 0], [1, 0, 1]]


def test_verification_rejects_an_archive_that_is_not_the_published_release(tmp_path):
    archive = _zip(tmp_path / "a.zip", {"ml-100k/u.data": "1\t10\t4\t50\n"})
    with pytest.raises(ValueError, match="sha256"):
        prepare_dataset("ml-100k", archive, tmp_path / "raw")
