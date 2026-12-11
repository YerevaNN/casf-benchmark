"""Stage only new code/config; reuse the single frozen model/runtime deployment."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from core import atomic_json, sha256


def main():
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--validation-job-id', required=True, type=int)
    arguments.add_argument('--stage', type=Path, required=True)
    args = arguments.parse_args()
    base = args.stage.parent
    code = Path(__file__).resolve().parent
    original = json.loads((base / 'deployment/deployment_manifest.json').read_text())
    files = {name: digest for name, digest in original['files'].items()
             if not name.startswith('code/') and name not in ['config.json', 'source_identity.json']}
    target = args.stage / 'code-v3'
    target.mkdir(parents=True, exist_ok=True)
    for path in code.iterdir():
        if path.is_file() and path.suffix in ['.py', '.sh', '.sbatch', '.txt']:
            shutil.copy2(path, target / path.name)
    for name in ['shared_storage_env.sh', 'toolchain_env.sh']:
        shutil.copy2(base / 'deployment/code' / name, target / name)
    for name in ['launch.sbatch', 'slot.sh']:
        path = target / name
        text = path.read_text().replace('${pilot_root}/code', '${pilot_root}/code-v3')
        text = text.replace('${pilot_root}/config.json', '${pilot_root}/config-v3.json')
        if name == 'launch.sbatch':
            text = text.replace('qwen-paper-pilot-4g', 'qwen-paper-pilot-v3-4g')
            text = text.replace('#SBATCH --time=20:00:00', '#SBATCH --time=20:00:00\n#SBATCH --no-requeue')
        path.write_text(text)
        path.chmod(0o755)
    config = json.loads((base / 'validation-v2/config.json').read_text())
    config.update({'deployment_manifest': 'deployment_manifest-v3.json', 'expanded_validation_required': True,
                   'validation_job_id': args.validation_job_id,
                   'validation_config_sha256': sha256(base / 'validation-v2/config.json'),
                   'validation_payload_manifest_sha256': sha256(base / 'validation-v2/manifest.json'),
                   'azure': {'publication': 'separate from GPU benchmark; durable lossless outbox',
                             'authentication_environment': ['AZURE_STORAGE_CONNECTION_STRING', 'AZURE_TABLE_ENDPOINT', 'AZURE_TABLE_NAME']}})
    atomic_json(args.stage / 'config-v3.json', config)
    identity = {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code, text=True).strip(),
                'source_directory': str(code), 'validation_job_id': args.validation_job_id,
                'tests': (base / 'pytest-autonomous-campaign-final.log').read_text().splitlines()[-1],
                'models_sha256': sha256(code / 'models.py')}
    atomic_json(args.stage / 'source_identity-v3.json', identity)
    for path in args.stage.rglob('*'):
        if path.is_file() and path.name != 'deployment_manifest-v3.json':
            files[str(path.relative_to(args.stage))] = sha256(path)
    original['files'] = files
    original['continuation'] = identity
    atomic_json(args.stage / 'deployment_manifest-v3.json', original)
    print(json.dumps({'stage': str(args.stage), 'manifest_files': len(files), 'large_artifacts_copied': 0}))


if __name__ == '__main__':
    main()
