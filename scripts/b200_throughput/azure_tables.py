"""Durable output manifests and resumable, lossless Azure Tables publication."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from core import atomic_json, sha256

CHUNK_BYTES = 48 * 1024
TEXT_SUFFIXES = {'.json', '.jsonl', '.txt', '.csv', '.py', '.sh', '.sbatch'}


def queue_outputs(root, checkpoint):
    root = Path(root)
    paths = set()
    for name in ['STATUS.json', 'generation_budget.json', 'REPORT.json', 'REPORT.txt',
                 'config-v3.json', 'source_identity-v3.json', 'deployment_manifest-v3.json',
                 'OPTIMIZATION_REPORT.json', 'OPTIMIZATION_REPORT.txt', 'FINAL_OPTIMIZATION_ANALYSIS.txt',
                 'config-replay.json', 'config-full.json', 'source-identity-replay.json', 'source-identity-full.json',
                 'source-manifest-replay.json', 'source-manifest-full.json',
                 'SUBMITTED_REPLAY.json', 'SUBMITTED_FULL.json', 'ENGINE_GATE_REPORT.json', 'SAMPLER_MICRO_REPORT.json',
                 'config-engine.json', 'qualified-full-config.json', 'source-identity-engine.json',
                 'source-manifest-engine.json', 'SUBMITTED_ENGINE.json',
                 'STOPPED_SERIALIZATION.json', 'RECOVERY_PAUSED.json']:
        if (root / name).is_file():
            paths.add(root / name)
    for directory in [root / name for name in ['results', 'diagnostics', 'failures', 'validation-v2',
            'resolved', 'inputs', 'baseline-provenance', 'figures', 'code-replay', 'code-full',
            'code-engine', 'azure-publisher']] + sorted((root / 'workers').glob('rank-*')):
        for path in directory.rglob('*'):
            if path.is_file() and path.suffix in TEXT_SUFFIXES | {'.npz', '.png'} and '.partial' not in path.name:
                paths.add(path)
    records = []
    for path in sorted(paths):
        logical = str(path.relative_to(root))
        if path.suffix in TEXT_SUFFIXES | {'.png'}:
            snapshot = root / 'azure-outbox/snapshots' / checkpoint / logical
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, snapshot)
            path = snapshot
        records.append({'path': str(path.relative_to(root)), 'logical_path': logical, 'sha256': sha256(path), 'bytes': path.stat().st_size})
    outbox = root / 'azure-outbox' / (checkpoint + '.json')
    atomic_json(outbox, {'run_id': root.resolve().name, 'checkpoint': checkpoint, 'files': records})
    atomic_json(root / 'azure-outbox/STATUS.json', {'state': 'awaiting_connection' if not configured() else 'ready_to_publish', 'checkpoint': checkpoint, 'files': len(records), 'scientific_outputs_retained': True})
    return outbox


def configured():
    return bool(os.environ.get('AZURE_TABLE_NAME') and (os.environ.get('AZURE_STORAGE_CONNECTION_STRING') or os.environ.get('AZURE_TABLE_ENDPOINT')))


def output_key(relative, checksum):
    # Content in the identity prevents stale upload receipts after a JSON report
    # is updated, and makes publication safe to resume after interruption.
    return hashlib.sha256((relative + ':' + checksum).encode()).hexdigest()


def upload(table, root, manifest, receipt_path):
    completed = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    for record in manifest['files']:
        key = output_key(record['path'], record['sha256'])
        if key in completed:
            continue
        path = root / record['path']
        if not path.resolve().is_relative_to(root.resolve()) or sha256(path) != record['sha256']:
            raise ValueError('Queued scientific output changed: ' + record['path'])
        partition = manifest['run_id'] + '-' + key[:2]
        chunks = []
        with path.open('rb') as stream:
            while payload := stream.read(CHUNK_BYTES):
                index = len(chunks)
                checksum = hashlib.sha256(payload).hexdigest()
                row = key + f'-{index:08d}'
                entity = {'PartitionKey': partition, 'RowKey': row, 'Kind': 'output_chunk',
                          'Path': record.get('logical_path', record['path']), 'FileSHA256': record['sha256'],
                          'ChunkIndex': index, 'ChunkSHA256': checksum, 'Payload': payload}
                table.upsert_entity(entity=entity, mode='replace')
                returned = table.get_entity(partition_key=partition, row_key=row)
                if bytes(returned['Payload']) != payload or returned['ChunkSHA256'] != checksum:
                    raise ValueError('Azure Tables read-back verification failed')
                chunks.append(checksum)
        entity = {'PartitionKey': partition, 'RowKey': key + '-manifest', 'Kind': 'output_manifest',
                  'Path': record.get('logical_path', record['path']), 'FileSHA256': record['sha256'], 'Bytes': record['bytes'], 'Chunks': len(chunks)}
        if path.suffix == '.json':
            document = json.loads(path.read_text())
            if isinstance(document, dict):
                for name in ['topology_id', 'smiles', 'attempts', 'successes', 'phase', 'stage',
                             'max_abs_difference', 'wall_seconds', 'passed', 'state', 'name', 'eligible',
                             'speedup_vs_hf', 'speedup_vs_previous_candidate', 'preferred_bound_passed',
                             'permissive_bound_passed', 'goal_reached', 'paired_valid',
                             'robust_chiral_volume_sign_flips', 'token_repeat_exact',
                             'eligible_for_full_run']:
                    value = document.get(name)
                    if isinstance(value, (str, bool, int, float)) and len(str(value)) < 4096:
                        entity['Metric_' + name] = value
        table.upsert_entity(entity=entity, mode='replace')
        returned = table.get_entity(partition_key=partition, row_key=key + '-manifest')
        if returned['FileSHA256'] != record['sha256'] or returned['Chunks'] != len(chunks):
            raise ValueError('Azure Tables manifest verification failed')
        completed[key] = {'path': record['path'], 'sha256': record['sha256'], 'verified_chunks': len(chunks)}
        atomic_json(receipt_path, completed)
    return sum(output_key(record['path'], record['sha256']) in completed for record in manifest['files'])


def publish(root, outbox):
    if not configured():
        raise RuntimeError('Azure Tables account/table/authentication is not configured; outputs remain queued')
    from azure.data.tables import TableServiceClient
    if os.environ.get('AZURE_STORAGE_CONNECTION_STRING'):
        client = TableServiceClient.from_connection_string(os.environ['AZURE_STORAGE_CONNECTION_STRING'])
    else:
        from azure.identity import DefaultAzureCredential
        client = TableServiceClient(endpoint=os.environ['AZURE_TABLE_ENDPOINT'], credential=DefaultAzureCredential())
    manifest = json.loads(outbox.read_text())
    with client:
        table = client.create_table_if_not_exists(os.environ['AZURE_TABLE_NAME'])
        count = upload(table, root, manifest, outbox.with_suffix('.uploaded.json'))
    atomic_json(root / 'azure-outbox/STATUS.json', {'state': 'published', 'checkpoint': manifest['checkpoint'], 'verified_files': count, 'scientific_outputs_retained': True})


def main():
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--root', type=Path, required=True)
    arguments.add_argument('--checkpoint', default='manual')
    arguments.add_argument('--publish', action='store_true')
    arguments.add_argument('--outbox', type=Path)
    args = arguments.parse_args()
    outbox = args.outbox or queue_outputs(args.root, args.checkpoint)
    if args.publish:
        publish(args.root, outbox)
    print(json.dumps({'outbox': str(outbox), 'published': args.publish}))


if __name__ == '__main__':
    main()
