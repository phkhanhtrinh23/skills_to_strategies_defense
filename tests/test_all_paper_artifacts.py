from sps.config import load_config
from sps.experiments import EXPERIMENTS, run_experiment
from sps.reporting.artifacts import PAPER_FIGURES, PAPER_TABLES, build_report


def test_reduced_grid_generates_every_paper_named_figure_and_table(tmp_path):
    config = load_config("configs/smoke.yaml")
    config["attack"]["rounds"] = 1
    config["attack"]["fake_users"] = 6
    config["data"].update({"users": 30, "items": 30})
    config["defense"]["names"] = ["fap", "multiview", "sps"]
    results = tmp_path / "results"
    for experiment in EXPERIMENTS:
        run_experiment(config, experiment, results)
    output = tmp_path / "artifacts"
    build_report(results, output)
    figures = {path.name for path in (output / "figures").glob("*")}
    tables = {path.name for path in (output / "tables").glob("*")}
    assert PAPER_FIGURES <= figures
    assert PAPER_TABLES <= tables
    for name in PAPER_FIGURES:
        assert (output / "figures" / name).stat().st_size > 0
    for name in PAPER_TABLES:
        assert (output / "tables" / name).stat().st_size > 0
