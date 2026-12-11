"""Prepare a four-GPU fresh-process test using retained BF16 compiler artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo, previous, destination, remote):
    if destination.exists():
        raise ValueError(f'Refusing to overwrite {destination}')
    plan = json.loads((previous/'plan.json').read_text())
    plan.update(experiment_id=destination.name,
        purpose='Four-GPU fresh-process reuse of existing compiled BF16 200-attempt shapes',
        generation_source_commit='2b4861c38c1a364fcd9045f2ca44e0d4c3bfa84d',
        maximum_failures=0, allow_candidate_failures=False)
    plan['candidates'] = []
    (destination/'configs').mkdir(parents=True)
    (destination/'launch').mkdir()
    shutil.copy2(previous/'configs/bf16-full.yaml',destination/'configs/bf16-full.yaml')
    for slot in range(4):
        plan['candidates'].append(dict(slot=slot,candidate_id=f'bf16-reuse-slot-{slot}',
            process_count=1,generator_config='configs/bf16-full.yaml',
            generator_config_sha256=digest(destination/'configs/bf16-full.yaml'),
            compiler_cache_root='/mnt/fs2/casf-chembl34/experiments/loqi-bf16-full100-qc-v2/runs/job-10543/bf16-full/cache',
            panel_shard=dict(count=4,index=slot,strategy='group_total_atom_count_v1'),
            required_config=dict(precision='bfloat16',precision_scope='full_model',
                egnn_message_projection='upstream_concat',dit_message_projection='upstream_concat')))
    (destination/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    for name in ('run_loqi_process_screen.py','inference_firebird_loqi_process_screen_slot.sh'):
        shutil.copy2(repo/'scripts'/name,destination/'launch'/name)
    launcher=(previous/'launch/run.sbatch').read_text()
    launcher=launcher.replace('loqi-bf16-full100-qc','loqi-bf16-cache-reuse')
    launcher=launcher.replace('#SBATCH --time=01:30:00','#SBATCH --time=00:30:00')
    launcher=launcher.replace('set -euo pipefail','set -euo pipefail\n'
        f'export CASF_SOURCE_COMMIT={plan["generation_source_commit"]}\n'
        'export PYTHONPATH="${CASF_REPO_ROOT:?}/src"')
    (destination/'launch/run.sbatch').write_text(launcher)
    files=sorted(p for p in destination.rglob('*') if p.is_file())
    (destination/'checksums.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(destination)}\n' for p in files))
    print(json.dumps(dict(experiment_root=str(destination),remote_root=remote,
                         total_attempts=40000,maximum_gpus=4)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--remote',required=True)
    a=p.parse_args()
    prepare(a.repo,a.previous,a.destination,a.remote)
