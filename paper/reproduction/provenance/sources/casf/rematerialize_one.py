#!/usr/bin/env python3
"""Rematerialize one ligand from remaining raw SDFs and write a stereo manifest part."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from casf_benchmark.generation.normalizer import (
    SAMPLED_TIERS,
    TIER_SUFFIXES,
    materialize_generation_root,
    write_manifest_part,
)

REPO_ROOT = Path("/home/mbedrosian/code/casf-benchmark")
CHEMBL_ROOT = Path("/mnt/weka/mbedrosian/data/chembl3d")
SKIP_DIR_PREFIXES = ("manifest", "quarantine", "fsq_bigdata_pretrain_job")


def ligand_offset(map_csv: Path, mol_id: str) -> int:
    with map_csv.open(newline="", encoding="utf-8") as handle:
        for offset, row in enumerate(csv.DictReader(handle)):
            if row["ligand_id"] == mol_id:
                return offset
    raise SystemExit(f"{mol_id} not in {map_csv}")


def raw_methods(generation_dir: Path) -> list[str]:
    methods: list[str] = []
    for path in sorted(generation_dir.iterdir()):
        if not path.is_dir():
            continue
        name = path.name
        if name.startswith(SKIP_DIR_PREFIXES) or name.endswith(TIER_SUFFIXES):
            continue
        methods.append(name)
    if not methods:
        raise SystemExit(f"no raw method dirs under {generation_dir}")
    return methods


def build_source_manifest(generation_dir: Path, mol_id: str, dest: Path) -> Path:
    methods = raw_methods(generation_dir)
    pre = generation_dir / "manifest.pre_sampled_qwen.tsv"
    current = generation_dir / "manifest.tsv"
    template_rows: list[dict[str, object]] = []
    for source in (pre, current):
        if not source.is_file():
            continue
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = list(reader.fieldnames or [])
            rows = [row for row in reader if row.get("mol_id") == mol_id]
        if rows:
            template_rows = rows
            break
    if not template_rows:
        raise SystemExit(f"no template rows for {mol_id} in {generation_dir}")
    fieldnames = list(template_rows[0].keys())
    by_method = {row["generation_method"]: row for row in template_rows}
    prototype = dict(template_rows[0])
    out_rows = []
    for method in methods:
        row = dict(by_method.get(method, prototype))
        row["mol_id"] = mol_id
        row["generation_method"] = method
        row["set_tier"] = ""
        out_rows.append(row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"source_manifest={dest} methods={methods}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--map-csv", type=Path, required=True)
    parser.add_argument("--ligand-dir", type=Path, required=True)
    parser.add_argument("--mol-id", required=True)
    parser.add_argument("--parts-dir", type=Path, required=True)
    parser.add_argument("--posebusters-workers", type=int, default=8)
    args = parser.parse_args()

    generation_dir = (args.root / "generation").resolve()
    offset = ligand_offset(args.map_csv, args.mol_id)
    source_manifest = generation_dir / "manifest_parts_stereo_rerun" / f"{args.mol_id}.source.tsv"
    build_source_manifest(generation_dir, args.mol_id, source_manifest)
    rows = materialize_generation_root(
        generation_dir=generation_dir,
        manifest_path=source_manifest,
        chembl_map_csv=args.map_csv.resolve(),
        ligand_dir=args.ligand_dir.resolve(),
        chembl_dataset_root=CHEMBL_ROOT,
        methods=None,
        limit=1,
        offset=offset,
        posebusters_workers=args.posebusters_workers,
        posebusters_energy_threads=1,
    )
    expected = {f"{method}_{tier}" for method in raw_methods(generation_dir) for tier in SAMPLED_TIERS}
    got = {row.generation_method for row in rows}
    print(f"materialized {len(rows)} rows for {args.mol_id} offset={offset}")
    print(f"methods_ok={expected <= got} extra={sorted(got - expected)} missing={sorted(expected - got)}")
    part_path = write_manifest_part(args.parts_dir, rows)
    print(f"wrote {part_path}")


if __name__ == "__main__":
    main()
