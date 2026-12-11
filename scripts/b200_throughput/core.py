"""CPU contracts and lossless per-ligand storage for the paper-pair pilot."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np


def canonical_gpu_uuid(value):
    return str(UUID(value.removeprefix('GPU-')))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def shard_rows(rows, rank, order='manifest'):
    """Keep fixed rank ownership while optionally grouping similar atom counts."""
    if order not in ['manifest', 'atom_count']:
        raise ValueError('Unknown ligand order: ' + order)
    shard = rows[rank::4]
    if order == 'manifest':
        return shard
    from rdkit import Chem

    def atoms(row):
        mol = Chem.MolFromSmiles(row['generator_prompt_smiles'])
        if mol is None:
            raise ValueError('Cannot order an invalid frozen ligand: ' + row['topology_id'])
        return mol.GetNumAtoms()

    return sorted(shard, key=atoms)


def read_manifest(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError('Frozen manifest hash mismatch')
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if len({r['topology_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate ligand identities')
    return rows


def attempt_seed(base, topology_id, index):
    key = f'{base}:{topology_id}:{index}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little') & 0x7fffffff


@dataclass
class Topology:
    row: dict
    tokens: tuple
    positions: tuple
    segments: tuple
    tail: str


def topology(row):
    from molgen3D.data_processing.smiles_encoder_decoder import tokenize_smiles, _expected_plain_token
    from molgen3D.data_processing.coordtoken import CodeStream, graph_mol, VOCAB
    from rdkit import Chem
    params = Chem.SmilesParserParams()
    params.removeHs = False
    original = Chem.MolFromSmiles(row['generator_prompt_smiles'], params)
    if original is None:
        raise ValueError('Invalid input SMILES')
    expected_atoms = [_expected_plain_token(a) for a in original.GetAtoms()]
    tokens = tuple(
        '[' + t['text'] + ']' if t['type'] == 'atom' and not t['text'].startswith('[')
        else t['text'] for t in tokenize_smiles(row['generator_prompt_smiles'], expected_atom_tokens=expected_atoms)
    )
    if any(t not in VOCAB for t in tokens):
        raise ValueError(f"Unsupported graph: {row['topology_id']}")
    positions = tuple(i for i, t in enumerate(tokens) if t.startswith('['))
    mol = graph_mol(CodeStream(tokens, positions, (0,) * len(positions), 0))
    if original is None or mol.GetNumAtoms() != original.GetNumAtoms():
        raise ValueError('Input graph atom count changed')
    # The format adds decorative brackets only; chemistry and atom order stay fixed.
    if Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True) != Chem.MolToSmiles(original, canonical=False, isomericSmiles=True):
        raise ValueError('Input graph round trip changed stereo/charge/hydrogens')
    segments, start = [], 0
    for p in positions:
        segments.append(''.join(tokens[start:p + 1]))
        start = p + 1
    return Topology(row, tokens, positions, tuple(segments), ''.join(tokens[start:]))


class Parser:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.start = tokenizer.convert_tokens_to_ids('[CONFORMER]')
        self.end = tokenizer.convert_tokens_to_ids('[/CONFORMER]')
        if self.end != 151672:
            raise ValueError('Wrong completion marker ID')
        self.fragments = {}

    def reference(self, ids, top):
        from molgen3D.data_processing.coordtoken import parse
        text = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        start = text.find('[CONFORMER]')
        end = text.find('[/CONFORMER]', start + len('[CONFORMER]'))
        if start < 0 or end < 0:
            return 'no_span', None
        try:
            s = parse(text[start + len('[CONFORMER]'):end])
        except ValueError:
            return 'parse_error', None
        if s.graph_tokens != top.tokens:
            return 'graph_mismatch', None
        return 'ok', s

    def direct(self, ids, top):
        from molgen3D.data_processing.coordtoken import CodeStream
        try:
            start = ids.index(self.start)
            end = ids.index(self.end, start + 1)
            codes, fragments = [], []
            for value in ids[start + 1:end]:
                if 147547 <= value <= 151642:
                    expected = '' if not codes else top.segments[len(codes) - 1]
                    if ''.join(fragments) != expected:
                        raise ValueError('Graph/code boundary differs')
                    codes.append(value - 147547)
                    fragments.clear()
                else:
                    if value not in self.fragments:
                        self.fragments[value] = self.tokenizer.decode([value], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    fragments.append(self.fragments[value])
            if len(codes) != len(top.positions) + 1 or ''.join(fragments) != top.tail:
                raise ValueError('Missing code or graph tail')
            return 'ok', CodeStream(top.tokens, top.positions, tuple(codes[1:]), codes[0])
        except (ValueError, IndexError):
            # Also preserves reference failure categories on unfamiliar tokenization.
            return self.reference(ids, top)

    def batch(self, ids, top, direct=True):
        started = time.perf_counter()
        fn = self.direct if direct else self.reference
        parsed = [fn(row, top) for row in ids]
        return parsed, time.perf_counter() - started


class Budget:
    """Reserve before a model call; failed/unfinished calls remain charged."""
    def __init__(self, path, limits):
        self.path, self.limits = Path(path), limits
        self.journal = self.path.with_suffix('.jsonl')
        self.state = {'counts': {}}
        self.submitted = set()
        if self.journal.exists():
            for line in self.journal.read_text().splitlines():
                call = json.loads(line)
                stage, ligand, begin, count = call['key']
                self.submitted.add(tuple(call['key']))
                self.state['counts'][stage] = self.state['counts'].get(stage, 0) + count

    def reserve(self, stage, ligand, begin, count):
        counts = self.state['counts']
        if stage not in self.limits or counts.get(stage, 0) + count > self.limits[stage]:
            raise RuntimeError(f'Generation budget exceeded for {stage}')
        key = [stage, ligand, begin, count]
        if tuple(key) in self.submitted:
            raise RuntimeError('Attempt already submitted; recover saved IDs before resuming')
        counts[stage] = counts.get(stage, 0) + count
        if sum(counts.values()) > sum(self.limits.values()):
            raise RuntimeError('Total generation budget exceeded')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open('a') as f:
            f.write(json.dumps({'key': key, 'reserved_at': time.time()}) + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.submitted.add(tuple(key))
        atomic_json(self.path, self.state)


def pack_ids(ids):
    lengths = np.asarray([len(row) for row in ids], dtype=np.int64)
    return np.asarray([v for row in ids for v in row], dtype=np.int32), np.r_[0, np.cumsum(lengths)]


def unpack_ids(values, offsets):
    return [values[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:])]


def save_tokens(path, ids, compressed=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values, offsets = pack_ids(ids)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        (np.savez_compressed if compressed else np.savez)(f, ids=values, offsets=offsets)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_tokens(path):
    with np.load(path, allow_pickle=False) as d:
        return unpack_ids(d['ids'], d['offsets'])


def store_ligand(directory, top, ids, statuses, coords, metrics, seed_base, compressed=True):
    started = time.perf_counter()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = top.row['topology_id']
    path = directory / (name + '.npz')
    receipt = directory / (name + '.json')
    if receipt.exists():
        raise RuntimeError('Refusing to overwrite committed results')
    coords = np.ascontiguousarray(coords, dtype=np.float32)
    if len(ids) != len(statuses) or coords.shape != (len(ids), len(top.positions), 3):
        raise ValueError('Incomplete per-attempt outputs')
    if any(s == 'ok' and not np.isfinite(c).all() for s, c in zip(statuses, coords)):
        raise ValueError('Successful attempt has nonfinite coordinates')
    values, offsets = pack_ids(ids)
    batch_size = metrics.get('hf_batch_size')
    seeds = np.asarray([attempt_seed(seed_base, name, (i // batch_size) * batch_size if batch_size else i) for i in range(len(ids))], dtype=np.int64)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        (np.savez_compressed if compressed else np.savez)(f, ids=values, offsets=offsets, status=np.asarray(statuses, dtype='U24'), coordinates=coords, attempt_index=np.arange(len(ids)), seeds=seeds)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # Verify lossless storage before sealing the shard, including invalid slots.
    with np.load(path, allow_pickle=False) as d:
        if d['coordinates'].tobytes() != coords.tobytes() or not np.array_equal(d['ids'], values):
            raise ValueError('Lossless storage verification failed')
    result = {'topology_id': name, 'smiles': top.row['generator_prompt_smiles'], 'attempts': len(ids), 'successes': statuses.count('ok'), 'failure_counts': {s: statuses.count(s) for s in set(statuses) if s != 'ok'}, 'sha256': sha256(path), 'bytes': path.stat().st_size, 'compressed': compressed, 'metrics': metrics}
    result['metrics']['compress_write_verify_seconds'] = time.perf_counter() - started
    result['metrics']['storage_interval'] = [started, time.perf_counter()]
    atomic_json(receipt, result)
    return result
