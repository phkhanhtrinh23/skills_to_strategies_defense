from sps.config import load_config
from sps.experiments import run_experiment
from sps.reporting import build_report


def test_report_builds_tables_and_figures_from_raw_records(tmp_path):
    config = load_config("configs/smoke.yaml")
    config["attack"]["rounds"] = 1
    config["defense"]["names"] = ["sps"]
    results = tmp_path / "results"
    run_experiment(config, "detection-performance", results)
    run_experiment(config, "profile-heatmaps", results)
    written = build_report(results, tmp_path / "artifacts")
    names = {path.name for path in written}
    assert "detection_performance.tex" in names
    assert "reliability_heatmap.png" in names
    assert "complementarity_matrix.png" in names
