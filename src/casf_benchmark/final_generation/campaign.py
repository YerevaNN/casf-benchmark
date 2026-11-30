"""Create deterministic, load-balanced work files for final Qwen generation."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


BUDGET_POLICY_VERSION = "chembl34-strict-rotors-qwen-v1"
BUDGETS = ((2, 10), (3, 100), (4, 800))
ROTATABLE_BOND_COLUMNS = (
    "strict_rotatable_bonds",
    "strict_rotatable_bond_count",
    "rotatable_bond_count",
    "num_rotatable_bonds",
)
SMILES_COLUMNS = ("generator_prompt_smiles", "canonical_isomeric_smiles", "smiles")
IDENTITY_COLUMNS = ("topology_id", "ligand_id", "molecule_id", "chembl_id")
SHAPE_COLUMNS = ("prompt_atom_count", "heavy_atom_count", "total_atom_count")
CAMPAIGN_COLUMNS = (
    "source_ordinal",
    "worker_rank",
    "rank_sequence",
    "strict_rotatable_bonds",
    "generation_budget",
    "budget_policy_version",
)


class CampaignPlanError(ValueError):
    """The input index or requested campaign decomposition is invalid."""


def generation_budget(strict_rotatable_bonds: int) -> int:
    """Return the requested full Qwen budget for a strict rotor count."""
    if isinstance(strict_rotatable_bonds, bool) or strict_rotatable_bonds < 0:
        raise CampaignPlanError("Strict rotatable-bond count must be a nonnegative integer")
    for maximum, budget in BUDGETS:
        if strict_rotatable_bonds <= maximum:
            return budget
    return 1_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _first_present(row: dict[str, str], names: Iterable[str], label: str) -> tuple[str, str]:
    for name in names:
        value = row.get(name, "").strip()
        if value:
            return name, value
    raise CampaignPlanError(f"Input row has no usable {label} column among {tuple(names)}")


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        if not fields:
            raise CampaignPlanError(f"Input index has no header: {path}")
        rows = list(reader)
    if not rows:
        raise CampaignPlanError(f"Input index has no rows: {path}")
    return fields, rows


def _normalize_rows(
    fields: list[str], rows: list[dict[str, str]]
) -> tuple[list[str], list[dict[str, str]]]:
    output_fields = list(fields)
    for required in ("topology_id", "generator_prompt_smiles", "strict_rotatable_bonds"):
        if required not in output_fields:
            output_fields.append(required)
    seen: set[str] = set()
    normalized: list[dict[str, str]] = []
    for ordinal, source in enumerate(rows):
        row = dict(source)
        _, identity = _first_present(row, IDENTITY_COLUMNS, "identity")
        _, smiles = _first_present(row, SMILES_COLUMNS, "SMILES")
        _, rotor_text = _first_present(row, ROTATABLE_BOND_COLUMNS, "strict rotor")
        try:
            rotors = int(rotor_text)
        except ValueError as exc:
            raise CampaignPlanError(f"{identity} has invalid strict rotor count {rotor_text!r}") from exc
        if rotors < 0:
            raise CampaignPlanError(f"{identity} has negative strict rotor count")
        if identity in seen:
            raise CampaignPlanError(f"Duplicate topology identity {identity}")
        seen.add(identity)
        row.update(
            {
                "topology_id": identity,
                "generator_prompt_smiles": smiles,
                "strict_rotatable_bonds": str(rotors),
                "source_ordinal": str(ordinal),
            }
        )
        normalized.append(row)
    return output_fields, normalized


def _shape_key(row: dict[str, str]) -> tuple[int, int, str]:
    for field in SHAPE_COLUMNS:
        value = row.get(field, "").strip()
        if value:
            try:
                return int(value), len(row["generator_prompt_smiles"]), row["topology_id"]
            except ValueError:
                pass
    return len(row["generator_prompt_smiles"]), len(row["generator_prompt_smiles"]), row["topology_id"]


def _open_deterministic_gzip(path: Path):
    raw = path.open("wb")
    compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    return io.TextIOWrapper(compressed, encoding="utf-8", newline="")


def _write_job(path: Path, fields: list[str], rows: list[dict[str, str]]) -> str:
    temporary = path.with_suffix(path.suffix + ".partial")
    with _open_deterministic_gzip(temporary) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return _sha256(path)


def _tier_jobs(
    rows: list[dict[str, str]], *, world_size: int, max_attempts_per_job: int
) -> list[list[dict[str, str]]]:
    if not rows:
        return []
    budget = int(rows[0]["generation_budget"])
    if any(int(row["generation_budget"]) != budget for row in rows):
        raise AssertionError("A tier job cannot mix generation budgets")
    per_rank_limit = max_attempts_per_job // world_size
    ligands_per_rank = per_rank_limit // budget
    if ligands_per_rank < 1:
        raise CampaignPlanError(
            f"max_attempts_per_job={max_attempts_per_job} cannot fit one "
            f"{budget}-attempt ligand on each of {world_size} workers"
        )
    ranked: list[list[dict[str, str]]] = [[] for _ in range(world_size)]
    for index, row in enumerate(sorted(rows, key=_shape_key)):
        rank = index % world_size
        assigned = dict(row)
        assigned["worker_rank"] = str(rank)
        assigned["rank_sequence"] = str(len(ranked[rank]))
        ranked[rank].append(assigned)
    jobs: list[list[dict[str, str]]] = []
    for begin in range(0, max(map(len, ranked)), ligands_per_rank):
        job: list[dict[str, str]] = []
        for rank_rows in ranked:
            job.extend(rank_rows[begin : begin + ligands_per_rank])
        job.sort(key=lambda row: (int(row["worker_rank"]), int(row["rank_sequence"])))
        jobs.append(job)
    return jobs


def materialize_campaign(
    index_path: Path,
    output_root: Path,
    *,
    world_size: int = 8,
    max_attempts_per_job: int = 20_000_000,
) -> dict[str, Any]:
    """Freeze deterministic per-job CSVs without expanding attempt-level rows."""
    index_path = Path(index_path).resolve()
    output_root = Path(output_root).resolve()
    if world_size < 1 or max_attempts_per_job < world_size:
        raise CampaignPlanError("world_size and max_attempts_per_job must be positive")
    if output_root.exists() and any(output_root.iterdir()):
        raise CampaignPlanError(f"Refusing to overwrite nonempty campaign directory {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "jobs").mkdir()
    source_fields, source_rows = _read_csv(index_path)
    fields, rows = _normalize_rows(source_fields, source_rows)
    output_fields = fields + [field for field in CAMPAIGN_COLUMNS if field not in fields]

    tiers: dict[int, list[dict[str, str]]] = defaultdict(list)
    rotor_counts: Counter[int] = Counter()
    for row in rows:
        rotors = int(row["strict_rotatable_bonds"])
        budget = generation_budget(rotors)
        row["generation_budget"] = str(budget)
        row["budget_policy_version"] = BUDGET_POLICY_VERSION
        tiers[budget].append(row)
        rotor_counts[rotors] += 1

    job_summaries: list[dict[str, Any]] = []
    ordinal = 0
    for budget in (10, 100, 800, 1_000):
        for tier_ordinal, job_rows in enumerate(
            _tier_jobs(
                tiers.get(budget, []),
                world_size=world_size,
                max_attempts_per_job=max_attempts_per_job,
            )
        ):
            name = f"job_{ordinal:04d}_b{budget}.csv.gz"
            path = output_root / "jobs" / name
            digest = _write_job(path, output_fields, job_rows)
            per_rank_ligands = Counter(int(row["worker_rank"]) for row in job_rows)
            per_rank_attempts = {
                str(rank): per_rank_ligands.get(rank, 0) * budget for rank in range(world_size)
            }
            attempts = len(job_rows) * budget
            if attempts > max_attempts_per_job:
                raise AssertionError("Planner exceeded the per-job attempt limit")
            job_summaries.append(
                {
                    "job_id": ordinal,
                    "tier_job_id": tier_ordinal,
                    "budget": budget,
                    "path": f"jobs/{name}",
                    "sha256": digest,
                    "ligands": len(job_rows),
                    "attempts": attempts,
                    "per_rank_attempts": per_rank_attempts,
                }
            )
            ordinal += 1

    by_budget = {
        str(budget): {
            "ligands": len(tiers.get(budget, [])),
            "attempts": len(tiers.get(budget, [])) * budget,
            "jobs": sum(job["budget"] == budget for job in job_summaries),
        }
        for budget in (10, 100, 800, 1_000)
    }
    summary = {
        "schema_version": 1,
        "budget_policy_version": BUDGET_POLICY_VERSION,
        "source_index": str(index_path),
        "source_index_sha256": _sha256(index_path),
        "world_size": world_size,
        "max_attempts_per_job": max_attempts_per_job,
        "ligands": len(rows),
        "attempts": sum(entry["attempts"] for entry in by_budget.values()),
        "by_budget": by_budget,
        "strict_rotatable_bond_distribution": {
            str(count): rotor_counts[count] for count in sorted(rotor_counts)
        },
        "jobs": job_summaries,
    }
    _atomic_json(output_root / "campaign.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--max-attempts-per-job", type=int, default=20_000_000)
    args = parser.parse_args()
    report = materialize_campaign(
        args.index,
        args.output,
        world_size=args.world_size,
        max_attempts_per_job=args.max_attempts_per_job,
    )
    print(json.dumps({key: report[key] for key in ("ligands", "attempts", "by_budget")}, indent=2))


if __name__ == "__main__":
    main()
