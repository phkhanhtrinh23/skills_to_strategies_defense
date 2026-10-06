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
    assert len(records) == 6
    assert {row["defense"] for row in records} == {"none", "multiview", "sps"}
    assert all(row["modeled_cost_ms"] >= 0 for row in records)
    assert manifest["experiment"] == "detection-performance"
