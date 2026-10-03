from __future__ import annotations

import argparse
import json

from sps.calibration import calibrate_profiles
from sps.config import load_config
from sps.experiments import EXPERIMENTS, run_experiment
from sps.reporting import build_report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="sps")
    commands = result.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-config")
    validate.add_argument("--config", required=True)
    calibrate = commands.add_parser("calibrate")
    calibrate.add_argument("--config", required=True)
    calibrate.add_argument("--output", required=True)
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
    elif args.command == "calibrate":
        print(calibrate_profiles(load_config(args.config), args.output))
    elif args.command == "run":
        output = run_experiment(load_config(args.config), args.experiment, args.output)
        print(output)
    else:
        for path in build_report(args.results, args.output):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
