"""Prepare a self-contained, checksummed pilot without changing source artifacts."""
import importlib.util
import json
import shutil
from pathlib import Path

from core import atomic_json, sha256

SOURCE = Path('/mnt/weka/mbedrosian/pretraining-runs/20261028-qwen17b-pair-v2/coordtoken/training/hf_exports/step-41054')
DECODER = Path('/mnt/weka/fgeikyan/CoordToken/artifacts/releases/coordtoken-atom12-reg1-casf-epoch2-20261020')
RUNTIME = Path('/mnt/weka/fgeikyan/CoordToken/research/coordtoken_encoding_20261019/source/src/molgen3D')
BUNDLE = Path('/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/release_bundles/firebird_b200_v6')
STAGE = Path('/mnt/weka/mbedrosian/outputs/b200-throughput-pilot-20261127/deployment')
REMOTE = '/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1'
WEIGHT_HASH = 'd21a09fe5931140e1f21f6c7aea0a29e89b8f2e8456d6ed186726e3f75d2ca4d'
DECODER_HASH = '37e5aa88c6e3de1dc04e87797b24ee1289eabc05b629719e3963301711390b32'


def main():
    if sha256(SOURCE / 'model-00001-of-00001.safetensors') != WEIGHT_HASH:
        raise ValueError('Wrong Qwen weights')
    if sha256(DECODER / 'model.pt') != DECODER_HASH:
        raise ValueError('Wrong CoordToken checkpoint')
    STAGE.mkdir(parents=True, exist_ok=True)
    prepare_path = Path('/mnt/weka/mbedrosian/code/casf-benchmark-qwen17b-v2/scripts/run_v2_coordtoken_generation.py')
    spec = importlib.util.spec_from_file_location('paper_prepare', prepare_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    derived, contract = module.prepare_inference_model(SOURCE, STAGE / 'model', DECODER / 'qwen_tokenizer/coordtoken_contract.json', RUNTIME / 'training/tokenizers/Qwen3_tokenizer_coordtoken_atom12_reg1')
    # Dereference model file links in tar during transfer. Sharded optimizer exports
    # are unnecessary and deliberately excluded from this inference deployment.
    for item in list(derived.iterdir()):
        if item.is_dir() and item.is_symlink():
            item.unlink()
    shutil.copy2(DECODER / 'model.pt', STAGE / 'decoder.pt')
    runtime_files = ['__init__.py', 'data_processing/__init__.py', 'data_processing/coordtoken.py', 'data_processing/coordtoken_model.py', 'data_processing/coordtoken_quantizer.py', 'data_processing/coordtoken_contract.py', 'data_processing/smiles_encoder_decoder.py', 'data_processing/smiles_encoder_decoder_fsq.py', 'data_processing/fsq.py']
    for name in runtime_files:
        dest = STAGE / 'runtime/molgen3D' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RUNTIME / name, dest)
    for panel in ['primary_1k', 'optimization_100']:
        dest = STAGE / 'inputs' / (panel + '.csv')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUNDLE / 'workloads' / panel / 'runtime_manifest.csv', dest)
    shutil.copytree(Path(__file__).parent, STAGE / 'code', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    helpers = Path('/tmp/casf-tiered-inference-next/scripts')
    # Preserve the account HOME; all application caches/temp paths are explicit.
    text = (helpers / 'inference_firebird_shared_storage_env.sh').read_text()
    text = text.replace('export HOME="${job_runtime_root}/home"\n', '')
    (STAGE / 'code/shared_storage_env.sh').write_text(text)
    shutil.copy2(helpers / 'inference_firebird_toolchain_env.sh', STAGE / 'code/toolchain_env.sh')
    config = {
        'root': REMOTE, 'model_path': REMOTE + '/model', 'decoder_path': REMOTE + '/decoder.pt',
        'world_size': 4, 'smoke_attempts_per_case': 8,
        'weight_sha256': WEIGHT_HASH, 'decoder_sha256': DECODER_HASH,
        'primary_hash': '71539306ee3b158abaa0441854a7de6c91b7156590c6c17bdd15aa94ed2a1c78',
        'panel_hash': 'cfdb7ea0666d2d3d9230f80185540014f477aa1144695f4d60bf1fa972368bac',
        'attempts_per_ligand': 1000, 'hf_batch_size': 128, 'decoder_chunk': 256,
        'active_sequences': 512, 'gpu_memory_utilization': 0.70, 'max_model_len': 4096,
        'seed_base': 20261127, 'max_new_tokens': 1000, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 50,
        'suppress_tokens': list(range(151929, 151936)),
        'coordinate_atol': 1e-4, 'minimum_free_vram_fraction': 0.05,
        'screen_min_relative_gain': 0.02, 'storage_floor_bytes': 32 * 1024**3,
        'parser_workers': 1, 'storage_workers': 1,
        'budget_limits': {'smoke': 1024, 'hf_full': 1000000, 'screen_control': 100000, 'screen_a2': 100000, 'screen_a4': 100000, 'candidate_full': 1000000},
        'mode_b': {'supported': False, 'reason': 'Offline vLLM owns a separate worker process; no verified shared-stream integration. Skip without redesign.'},
        'precision': {'qwen': 'bfloat16', 'decoder': 'float32', 'float32_matmul_precision': 'high', 'allow_tf32': True},
    }
    atomic_json(STAGE / 'config.json', config)
    files = {str(p.relative_to(STAGE)): sha256(p) for p in STAGE.rglob('*') if p.is_file() and p.name != 'deployment_manifest.json' and '__pycache__' not in p.parts}
    atomic_json(STAGE / 'deployment_manifest.json', {'files': files, 'training_export': str(SOURCE), 'decoder_source': str(DECODER), 'runtime_source': str(RUNTIME), 'prepare_source_sha256': sha256(prepare_path), 'derived_contract': contract})
    print(json.dumps({'stage': str(STAGE), 'files': len(files), 'weight_sha256': WEIGHT_HASH, 'decoder_sha256': DECODER_HASH}))


if __name__ == '__main__':
    main()
