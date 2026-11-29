"""Lossless cloud chunking, read-back checks, and idempotent upload recovery."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from azure_tables import CHUNK_BYTES, output_key, upload, queue_outputs


class Table:
    def __init__(self):
        self.rows = {}
        self.writes = 0

    def upsert_entity(self, entity, mode):
        assert mode == 'replace'
        self.rows[entity['PartitionKey'], entity['RowKey']] = dict(entity)
        self.writes += 1

    def get_entity(self, partition_key, row_key):
        return self.rows[partition_key, row_key]


def test_chunks_roundtrip_and_completed_files_are_not_reuploaded(tmp_path):
    payload = bytes(range(256)) * (CHUNK_BYTES // 256 + 3)
    (tmp_path / 'coords.npz').write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {'run_id': 'pilot', 'files': [{'path': 'coords.npz', 'sha256': digest, 'bytes': len(payload)}]}
    table = Table()
    receipt = tmp_path / 'receipt.json'
    assert upload(table, tmp_path, manifest, receipt) == 1
    chunks = sorted((entity for entity in table.rows.values() if entity['Kind'] == 'output_chunk'), key=lambda x: x['ChunkIndex'])
    assert b''.join(entity['Payload'] for entity in chunks) == payload
    assert all(len(entity['Payload']) <= CHUNK_BYTES for entity in chunks)
    writes = table.writes
    upload(table, tmp_path, manifest, receipt)
    assert table.writes == writes
    assert output_key('coords.npz', digest) != output_key('coords.npz', 'different')


def test_changed_queued_output_is_never_uploaded(tmp_path):
    path = tmp_path / 'coords.npz'
    path.write_bytes(b'changed')
    manifest = {'run_id': 'pilot', 'files': [{'path': path.name, 'sha256': 'wrong', 'bytes': 7}]}
    with pytest.raises(ValueError, match='changed'):
        upload(Table(), tmp_path, manifest, tmp_path / 'receipt.json')


def test_optimization_export_snapshots_provenance_and_excludes_cache_and_models(tmp_path, monkeypatch):
    monkeypatch.delenv('AZURE_STORAGE_CONNECTION_STRING', raising=False)
    monkeypatch.delenv('AZURE_TABLE_ENDPOINT', raising=False)
    files = {'OPTIMIZATION_REPORT.json': '{"name":"trial","speedup_vs_hf":12.5,"goal_reached":false}',
             'config-full.json': '{}', 'resolved/trial.json': '{}',
             'code-full/optimization_full.py': '# frozen source\n',
             'code-engine/optimization_engine_gate.py': '# frozen repeatability gate\n',
             'config-engine.json': '{"pause_request_admission":true}\n',
             'ENGINE_GATE_REPORT.json': '{"gates":[]}\n',
             'failures/setup.json': '{"error":"request mapping"}\n',
             'inputs/primary_1k.csv': 'topology_id\nligand\n',
             'figures/throughput.png': 'opaque image bytes',
             'baseline-provenance/source.json': '{}', 'cache/private.json': 'secret',
             'model/weights.npz': 'large frozen weights', 'results/incomplete.json.partial': '{}'}
    for name, value in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
    outbox = queue_outputs(tmp_path, 'complete')
    manifest = json.loads(outbox.read_text())
    paths = {f['logical_path'] for f in manifest['files']}
    assert paths == {n for n in files if n not in ['cache/private.json', 'model/weights.npz', 'results/incomplete.json.partial']}
    assert manifest['run_id'] == tmp_path.name
    assert all(f['path'].startswith('azure-outbox/snapshots/complete/') for f in manifest['files'])
    (tmp_path / 'code-full/optimization_full.py').write_text('# later source\n')
    source = next(f for f in manifest['files'] if f['logical_path'] == 'code-full/optimization_full.py')
    assert (tmp_path / source['path']).read_text() == '# frozen source\n'
    table = Table()
    upload(table, tmp_path, manifest, tmp_path / 'uploaded.json')
    entity = next(e for e in table.rows.values() if e['Kind'] == 'output_manifest' and e['Path'] == 'OPTIMIZATION_REPORT.json')
    assert entity['Metric_name'] == 'trial' and entity['Metric_speedup_vs_hf'] == 12.5
