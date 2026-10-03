#!/usr/bin/env python3
from __future__ import annotations

import argparse

from sps.config import load_config
from sps.experiments import EXPERIMENTS, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    config = load_config(args.config)
    for experiment in EXPERIMENTS:
        print(run_experiment(config, experiment, args.output))


if __name__ == "__main__":
    main()
