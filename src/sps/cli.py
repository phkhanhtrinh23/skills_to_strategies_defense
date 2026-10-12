from __future__ import annotations

import argparse
import json

from sps.calibration import calibrate_profiles
from sps.config import load_config
from sps.data.prepare import SOURCES, prepare_dataset
from sps.experiments import EXPERIMENTS, run_experiment
from sps.preflight import preflight
from sps.reporting import build_report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="sps")
    commands = result.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-config")
    validate.add_argument("--config", required=True)
    check = commands.add_parser("preflight")
    check.add_argument("--config", required=True)
    prepare = commands.add_parser("prepare-data")
    prepare.add_argument("--dataset", required=True, choices=sorted(SOURCES))
    prepare.add_argument("--archive", required=True)
    prepare.add_argument("--root", default="data/raw")
    prepare.add_argument("--no-verify", action="store_true")
    calibrate = commands.add_parser("calibrate")
    calibrate.add_argument("--config", required=True)
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--runs", type=int)
    calibrate.add_argument(
        "--exclude",
        help="leave one factor out of calibration, e.g. dataset=ml-1m, victim=gmf, attack=goat",
    )
    run = commands.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    run.add_argument("--output")
    report = commands.add_parser("report")
    report.add_argument("--results", required=True)
    report.add_argument("--output", required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "validate-config":
        config = load_config(args.config)
        print(json.dumps(config, indent=2))
    elif args.command == "preflight":
        status = preflight(load_config(args.config))
        print(json.dumps(status, indent=2))
        return 1 if status["missing"] else 0
    elif args.command == "prepare-data":
        print(prepare_dataset(args.dataset, args.archive, args.root, verify=not args.no_verify))
    elif args.command == "calibrate":
        config = load_config(args.config)
        if args.runs is not None:
            config.setdefault("calibration", {})["runs"] = args.runs
        exclude = dict([args.exclude.split("=", 1)]) if args.exclude else None
        print(calibrate_profiles(config, args.output, exclude))
    elif args.command == "run":
        output = run_experiment(load_config(args.config), args.experiment, args.output)
        print(output)
    else:
        for path in build_report(args.results, args.output):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
