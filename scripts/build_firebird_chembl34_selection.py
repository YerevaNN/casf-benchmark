#!/usr/bin/env python3
"""Freeze the authoritative Firebird primary and optimization workloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casf_benchmark.pilot.firebird_selection import build_firebird_workloads


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--selection-timestamp")
    args = parser.parse_args()
    result = build_firebird_workloads(
        index_root=args.index_root,
        output_root=args.output_root,
        repo_root=args.repo_root,
        selection_timestamp=args.selection_timestamp,
    )
    print(json.dumps(result["audit"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
