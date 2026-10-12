import json

from sps.config import load_config
from sps.experiments import run_experiment


def test_detection_performance_writes_records_and_manifest(tmp_path):
    config = load_config("configs/smoke.yaml")
    config["attack"]["rounds"] = 2
    config["defense"]["names"] = ["multiview", "sps"]
    output = run_experiment(config, "detection-performance", tmp_path)
    records = json.loads((output / "records.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    # 3 defenders x 2 rounds x 1 seed x 2 reserved target items (one target per episode).
    assert len(records) == 12
    assert {row["defense"] for row in records} == {"none", "multiview", "sps"}
    assert len({row["target"] for row in records}) == 2
    assert all(row["modeled_cost_ms"] >= 0 for row in records)
    assert manifest["experiment"] == "detection-performance"
