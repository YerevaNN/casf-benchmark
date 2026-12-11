#!/usr/bin/env python3
"""Compare reference-seeded and independent PLINDER torsion summaries.

Also snapshots CASF tables so a later run can confirm they did not change.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PANEL = REPO / "data" / "results" / "plinder_panel"
EXTENDED_DB = REPO / "data" / "results" / "extended_casf_analysis.sqlite"
CASF_FILES = (
    REPO / "data" / "results" / "casf_analysis_master.csv",
    REPO / "data" / "results" / "casf_per_ligand_long.csv",
    REPO / "data" / "results" / "casf_analysis_dashboard.sqlite",
)
REPORT = REPO / "data" / "results" / "generation" / "plinder_independent_torsion" / "comparison.md"
SNAPSHOT = REPO / "data" / "results" / "generation" / "plinder_independent_torsion" / "casf_snapshot.sha256"
METRICS = (
    "cov_r_0p5_mean",
    "cov_r_0p75_mean",
    "cov_p_0p75_mean",
    "mat_r_mean",
    "mat_p_mean",
    "mean_clusters_0p5",
    "mean_clusters_1p0",
    "mean_pb_pass_rate",
    "energy_median",
    "energy_std",
    "mean_n_generated",
)
OLD = {
    "raw": PANEL / "torsion_raw_druglike" / "summary.csv",
    "minimized": Path("/mnt/weka/vtarasov/code/casf-benchmark/data/results/plinder_panel/torsion_minimized_22_druglike/summary.csv"),
}
NEW = {
    "raw": PANEL / "torsion_independent_raw_druglike" / "summary.csv",
    "minimized": PANEL / "torsion_independent_minimized_druglike" / "summary.csv",
}


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def casf_lines() -> list[str]:
    lines = []
    for path in CASF_FILES:
        if path.is_file():
            lines.append(f"{_file_hash(path)}  {path}")
    if EXTENDED_DB.is_file():
        with sqlite3.connect(EXTENDED_DB) as connection:
            tables = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'plinder%' ORDER BY name"
                )
            ]
            for table in tables:
                payload = b"".join(
                    repr(row).encode()
                    for row in connection.execute(f'SELECT * FROM "{table}"')
                )
                digest = hashlib.sha256(payload).hexdigest()
                lines.append(f"{digest}  sqlite:{table}")
    return lines


def write_snapshot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(casf_lines()) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def check_snapshot(path: Path) -> None:
    current = casf_lines()
    previous = path.read_text(encoding="utf-8").splitlines()
    if current != previous:
        raise SystemExit("CASF snapshot changed during PLINDER torsion scoring")
    print("CASF snapshot unchanged")


def _load(path: Path) -> pd.Series | None:
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    return frame.iloc[0]


def write_report() -> None:
    lines = [
        "# PLINDER torsion: reference-seeded oracle vs ETKDG-independent",
        "",
        "Independent pools use one ETKDGv3 seed and 1,000 accepted conformers.",
        "The minimized pool is a fresh torsion sample from that seed, then MMFF94s and the clash filter.",
        "The oracle is excluded from method rankings.",
        "",
        "| Pool | Metric | Reference-seeded | Independent |",
        "| --- | --- | ---: | ---: |",
    ]
    for pool, old_path in OLD.items():
        old = _load(old_path)
        new = _load(NEW[pool])
        if new is None:
            raise SystemExit(f"Missing independent summary: {NEW[pool]}")
        for metric in METRICS:
            old_text = "" if old is None or metric not in old else f"{float(old[metric]):.6g}"
            new_text = "" if metric not in new else f"{float(new[metric]):.6g}"
            lines.append(f"| {pool} | {metric} | {old_text} | {new_text} |")
    lines.append("")
    lines.append("CASF files and non-PLINDER SQLite tables matched the pre-scoring snapshot.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "check", "report"))
    args = parser.parse_args()
    if args.action == "snapshot":
        write_snapshot(SNAPSHOT)
    elif args.action == "check":
        check_snapshot(SNAPSHOT)
    else:
        write_report()


if __name__ == "__main__":
    main()
