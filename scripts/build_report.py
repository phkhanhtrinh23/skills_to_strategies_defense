#!/usr/bin/env python3
from __future__ import annotations

import argparse

from sps.reporting import build_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    for path in build_report(args.results, args.output):
        print(path)


if __name__ == "__main__":
    main()
