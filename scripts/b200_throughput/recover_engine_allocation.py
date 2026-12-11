"""Run a frozen recovery payload and release the paused allocation controller."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job-id', type=int, required=True)
    parser.add_argument('--paused-root', type=Path, required=True)
    parser.add_argument('--paused-controller-pid', type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.root / 'config-engine.json').read_text())
    if not config['reuse_allocation'] or args.paused_controller_pid <= 0:
        raise ValueError('Recovery requires an explicit paused controller and reusable allocation')
    source, code = Path(config['source_root']), args.root / 'code-engine'
    env = dict(os.environ)
    env.update(CASF_LIBRARY_CACHE_ROOT=str(source / 'cache'), CASF_ARTIFACT_ROOT=str(source),
        PYTHONPATH=str(source / 'runtime') + ':' + str(code), PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
        TORCH_EXTENSIONS_DIR=str(source / 'cache/torch-extensions'))
    env.pop('SLURM_TRES_PER_TASK', None)
    step = ['srun', f'--jobid={args.job_id}', '--overlap', '--exact', '--nodes=1',
            '--ntasks=1', '--cpus-per-task=1', '--mem=0', '--gres=none']
    python = '/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python'
    setup = 'source "$1/shared_storage_env.sh"\nsource "$1/toolchain_env.sh"\nexec "$2" "$1/optimization_engine_campaign.py" "$3"'
    command = step + [f'--output={args.root}/slurm/recovery-control-%j.out',
        f'--error={args.root}/slurm/recovery-control-%j.err', 'bash', '-c', setup,
        'recovery', str(code), python, str(args.root / 'config-engine.json')]
    began = time.time()
    receipt = {'job_id': str(args.job_id), 'paused_controller_pid': args.paused_controller_pid,
               'started_at': began, 'source_root': str(args.root)}
    try:
        result = subprocess.run(command, env=env)
        receipt['returncode'] = result.returncode
    except BaseException as exc:
        receipt['controller_error'] = repr(exc)
        raise
    finally:
        # Check the exact owned process before resuming; never signal a reused PID.
        resume = ('from pathlib import Path; import os,signal,sys\n'
            'p=Path("/proc")/sys.argv[1]\n'
            'if p.exists():\n'
            ' args=(p/"cmdline").read_bytes().split(b"\\0")\n'
            ' expected=(str(Path(sys.argv[2])/"code-engine/optimization_engine_campaign.py")).encode()\n'
            ' if p.stat().st_uid==os.getuid() and expected in args:\n'
            '  os.kill(int(sys.argv[1]),signal.SIGCONT)\n')
        resumed = subprocess.run(step + ['python3', '-c', resume,
            str(args.paused_controller_pid), str(args.paused_root)], env=env)
        receipt.update({'resume_returncode': resumed.returncode, 'finished_at': time.time()})
        path = args.root / 'results/recovery-controller.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.partial')
        temporary.write_text(json.dumps(receipt, indent=2) + '\n')
        temporary.replace(path)
    if receipt.get('returncode'):
        raise SystemExit(receipt['returncode'])


if __name__ == '__main__':
    main()
