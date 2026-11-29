"""Lossless cloud chunking, read-back checks, and idempotent upload recovery."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from azure_tables import CHUNK_BYTES, output_key, upload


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
