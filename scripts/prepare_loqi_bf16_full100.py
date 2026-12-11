#!/usr/bin/env python3
"""Freeze the full-cohort BF16 reassessment without modifying inference code."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import yaml


GENERATION_COMMIT = "2b4861c38c1a364fcd9045f2ca44e0d4c3bfa84d"
WORKLOAD_SHA256 = "bae1fece90d607ca2ac0654e9d55ff65665c9e0b1623c06cf222892f43487f58"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo: Path, output: Path, workload: Path):
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    if sha256(workload) != WORKLOAD_SHA256:
        raise ValueError("Frozen 100-ligand workload checksum mismatch")
    with workload.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 100 or len({r['topology_id'] for r in rows}) != 100:
        raise ValueError("Need exactly 100 distinct frozen ligands")
    base = yaml.safe_load((repo / "deployment/configs/firebird_loqi_opt_factored_both_prod200_v1.yaml").read_text())
    control = dict(base, dit_message_projection="upstream_concat", egnn_message_projection="upstream_concat")
    policies = [
        ("fp32-matched", control),
        ("bf16-full", dict(control, precision="bfloat16", precision_scope="full_model")),
        ("bf16-features", dict(control, precision="bfloat16", precision_scope="dit_features")),
        ("fp32-factored", base),
    ]
    output.mkdir(parents=True)
    (output / "configs").mkdir()
    (output / "launch").mkdir()
    candidates = []
    for slot, (name, config) in enumerate(policies):
        path = output / "configs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        candidates.append(dict(slot=slot, candidate_id=name, process_count=1,
            generator_config=f"configs/{name}.yaml", generator_config_sha256=sha256(path),
            required_config={k:config[k] for k in ("precision","dit_message_projection","egnn_message_projection")},
        ))
    plan = dict(format_version=1, experiment_id=output.name,
        purpose="Full frozen-100 BF16 comparison; quality is not gated by raw pairwise RMSD",
        workload_sha256=WORKLOAD_SHA256, generation_source_commit=GENERATION_COMMIT,
        attempts_per_ligand=200, repetitions=2, warmup_target_index=0,
        maximum_failures=40000, allow_candidate_failures=True,
        panel=dict(algorithm="all_workload_target_indexes_v1", size=100,
                   target_indexes_sha256=hashlib.sha256(','.join(map(str, range(100))).encode()).hexdigest()),
        required_config={k:control[k] for k in (
            "n_steps","execution","compile_dynamic","compile_recompile_limit",
            "reference_batch_size","max_batch_size","benchmark_request_chunk_size",
            "postprocess","post_generation_minimization","topology_batching")},
        candidates=candidates,
        resource_contract=dict(node="b200-4c", allocated_b200_count=4, one_process_per_gpu=True),
        repetition_contract="Repeated timing passes use the same frozen attempt seeds; they are not independent stochastic replicates",
        quality_contract=dict(
            geometry_checks="Existing immutable QC flags; report core geometry and strict QC including extent separately",
            diversity="Equal-size QC-passing pools only; per-ligand metrics, medians, clusters and bidirectional ensemble matching",
            raw_pairwise_rmsd="Diagnostic only; never an automatic quality-rejection criterion",
            noninferiority_margin_absolute=0.01, ligand_bootstrap_samples=10000,
            uncertainty="Paired ligand-level bootstrap intervals; indeterminate is not a pass",
            experimental_accuracy_claim=False, automatic_production_promotion=False,
            postprocessing="None; QC selection is analysis-only and never deletes or edits stored outputs"))
    (output / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True)+"\n")
    for name in ("run_loqi_process_screen.py", "inference_firebird_loqi_process_screen_slot.sh"):
        shutil.copy2(repo / "scripts" / name, output / "launch" / name)
    launcher = (repo / "scripts/inference_firebird_loqi_process_screen.sbatch").read_text()
    launcher = launcher.replace("#SBATCH --job-name=casf-loqi-200-screen", "#SBATCH --job-name=loqi-bf16-full100-qc")
    launcher = launcher.replace("#SBATCH --mem=700G", "#SBATCH --mem=128G\n#SBATCH --nodelist=b200-4c")
    launcher = launcher.replace("#SBATCH --time=01:00:00", "#SBATCH --time=01:30:00")
    launcher = launcher.replace('set -euo pipefail',
        'set -euo pipefail\n'
        f'export CASF_SOURCE_COMMIT={GENERATION_COMMIT}\n'
        'export PYTHONPATH="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}/src"')
    launcher = launcher.replace('experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"',
        'available_bytes="$(df --output=avail -B1 /mnt/fs2 | tail -1 | tr -d \' \')"\n'
        'if (( available_bytes < 30 * 1024 * 1024 * 1024 )); then\n'
        '  echo "Shared storage below 30 GiB; refusing to start" >&2; exit 2\nfi\n'
        'experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"')
    (output / "launch/run.sbatch").write_text(launcher)
    files = sorted(p for p in output.rglob('*') if p.is_file())
    (output / "checksums.sha256").write_text(''.join(f"{sha256(p)}  {p.relative_to(output)}\n" for p in files))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo, args.output, args.workload), indent=2))
