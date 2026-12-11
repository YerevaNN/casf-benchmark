"""Freeze the winning LoQI configuration for one million distinct attempts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo, previous, destination):
    if destination.exists():
        raise ValueError('Refusing to overwrite an experiment')
    if subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip():
        raise ValueError('Commit benchmark source before freezing the experiment')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    plan=json.loads((previous/'plan.json').read_text())
    generation_commit=plan['source_commit']
    remote=Path('/mnt/fs2/casf-chembl34/experiments')/destination.name
    install=Path('/mnt/fs2/casf-chembl34/node-runtime/b200-4c')
    source=install/'source'/generation_commit[:9]
    release=Path('/mnt/fs2/casf-chembl34/releases/firebird_b200_v6')
    for name in ('configs','launch','runner'):
        (destination/name).mkdir(parents=True,exist_ok=True)
    runner=destination/'runner/run_loqi_production_screen.py'
    shutil.copy2(repo/'scripts/run_loqi_production_screen.py',runner)
    names=[c['case_id'] for c in plan['cases']]
    for case in plan['cases']:
        shutil.copy2(previous/case['config'],destination/case['config'])
        if digest(destination/case['config'])!=case['config_sha256']:
            raise ValueError('Winning configuration changed')
        case.update(distinct_attempt_chunks=True,repetitions=10,pipeline_passes=list(range(10)),
            packing_by_pass={str(i):1024 for i in range(10)},packing_cap=1024,
            synchronization_group=dict(id='million-distinct-attempts',members=names))
    plan.update(experiment_id=destination.name,stage='million-distinct-100-chunks',attempts_per_ligand=1000,
        runner_source_commit=commit,runner_sha256=digest(runner),
        expected_package_sha256='207553d0d680368a57198d146166099c8d899d3584903cd9d7decafd09ad655f',
        pass_contract=[f'distinct-attempts-{i*100:04d}-{(i+1)*100-1:04d}' for i in range(10)],
        total_attempts=1000000,ligands=1000,production_population_run=False,
        count_contract='Exactly indexes 0..999 per ligand; ten disjoint 100-attempt chunks, not seed replays',
        selection_contract='No tuning: one fixed previously quality-qualified winning configuration',
        quality_reference='Historical sealed FP32 million, all 1000 attempts per ligand',
        benchmark_estimate=dict(warm_generation_seconds=1147.8,queue_time_included=False,
            startup_and_cache_loading_additional=True),
        quality_contract=dict(plan['quality_contract'],full_cohort_ligands=1000,
            allow_reference_unassessable_diversity=True))
    (destination/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    launcher=f'''#!/bin/bash
#SBATCH --job-name=loqi-million-prod100
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --nodelist=b200-4c
#SBATCH --ntasks=4
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --signal=B:USR1@300
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.err
set -euo pipefail
export CASF_INSTALL_ROOT={install}
export CASF_RELEASE_ROOT={release}
export CASF_ENV_ROOT={install}/envs
export CASF_REPO_ROOT={source}
export CASF_SOURCE_COMMIT={generation_commit}
export CASF_EXPERIMENT_ROOT={remote}
export CASF_EXPERIMENT_PLAN={remote}/plan.json
source "${{CASF_RELEASE_ROOT}}/launch/inference_firebird_shared_storage_env.sh"
source "${{CASF_REPO_ROOT}}/scripts/inference_firebird_toolchain_env.sh"
cd "${{CASF_EXPERIMENT_ROOT}}"
sha256sum --quiet -c checksums.sha256
available_bytes="$(df --output=avail -B1 /mnt/fs2 | tail -1 | tr -d ' ')"
if (( available_bytes < 30 * 1024 * 1024 * 1024 )); then
  echo 'Shared storage below 30 GiB; refusing local fallback' >&2; exit 2
fi
export CASF_EXPERIMENT_OUTPUT="${{CASF_EXPERIMENT_ROOT}}/runs/job-${{SLURM_JOB_ID}}"
mkdir -p "${{CASF_EXPERIMENT_OUTPUT}}"
telemetry_pid=""
active_step=""
cleanup() {{
  for pid in "${{active_step}}" "${{telemetry_pid}}"; do
    if [[ -n "${{pid}}" ]] && kill -0 "${{pid}}" 2>/dev/null; then
      kill -TERM "${{pid}}" 2>/dev/null || true
      wait "${{pid}}" 2>/dev/null || true
    fi
  done
}}
trap cleanup EXIT USR1 TERM INT
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits --loop=5 > "${{CASF_EXPERIMENT_OUTPUT}}/gpu-telemetry.csv" &
telemetry_pid=$!
env -u SLURM_TRES_PER_TASK srun --ntasks=4 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores --cpus-per-task=16 bash "${{CASF_EXPERIMENT_ROOT}}/launch/slot.sh" &
active_step=$!
wait "${{active_step}}"
active_step=""
'''
    (destination/'launch/run.sbatch').write_text(launcher)
    slot=(previous/'launch/slot.sh').read_text().replace(
        '"${CASF_REPO_ROOT}/scripts/run_loqi_production_screen.py"',
        '"${CASF_EXPERIMENT_ROOT}/runner/run_loqi_production_screen.py"')
    (destination/'launch/slot.sh').write_text(slot)
    files=sorted(p for p in destination.rglob('*') if p.is_file())
    (destination/'checksums.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(destination)}\n' for p in files))
    print(json.dumps(dict(experiment=str(destination),remote=str(remote),runner_source_commit=commit,
        generation_source_commit=generation_commit,planned_attempts=1000000)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.repo,args.previous,args.destination)
