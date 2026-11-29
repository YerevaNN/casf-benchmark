"""Compare saved million-attempt streams by ligand and attempt, without sampling."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from core import atomic_json, read_manifest, sha256


def equal_sequences(left, right):
    if (np.array_equal(left['offsets'], right['offsets'])
            and np.array_equal(left['ids'], right['ids'])):
        return np.ones(len(left['offsets']) - 1, dtype=bool)
    return np.asarray([np.array_equal(left['ids'][a:b], right['ids'][c:d])
        for a, b, c, d in zip(left['offsets'][:-1], left['offsets'][1:],
                              right['offsets'][:-1], right['offsets'][1:])])


def load_checked(path):
    receipt = json.loads(path.with_suffix('.json').read_text())
    if sha256(path) != receipt['sha256'] or receipt['attempts'] != 1000:
        raise ValueError('Saved attempt checksum/coverage changed: ' + str(path))
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ['ids', 'offsets', 'status', 'attempt_index', 'seeds']}
    if (arrays['attempt_index'].tolist() != list(range(1000))
            or len(arrays['offsets']) != 1001 or len(arrays['status']) != 1000
            or arrays['offsets'][0] != 0 or arrays['offsets'][-1] != len(arrays['ids'])
            or np.any(np.diff(arrays['offsets']) < 0)):
        raise ValueError('Saved attempt layout changed: ' + str(path))
    return arrays


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    rows = read_manifest(Path(config['primary_manifest']), config['primary_hash'])
    if len(rows) != 1000:
        raise ValueError('Expected frozen 1,000-ligand workload')
    began, results = time.perf_counter(), []
    reference = config['reference']
    references, read_bytes = {}, 0
    read_limit = config.get('read_limit_bytes_per_second', 0)

    def checked(path):
        nonlocal read_bytes
        arrays = load_checked(path)
        # Checksum plus NPZ reads are bounded by two complete file reads.
        read_bytes += 2 * path.stat().st_size
        if read_limit:
            time.sleep(max(0., began + read_bytes / read_limit - time.perf_counter()))
        return arrays
    for candidate in config['candidates']:
        totals = {'attempts': 0, 'identical_token_sequences': 0, 'different_token_sequences': 0,
                  'status_mismatches': 0, 'status_mismatches_with_identical_tokens': 0}
        examples = []
        for rank in range(4):
            for row in rows[rank::4]:
                ligand = row['topology_id']
                relative = Path('workers') / f'rank-{rank}' / 'results'
                if ligand not in references:
                    references[ligand] = checked(Path(reference['root']) / relative / reference['phase'] / (ligand + '.npz'))
                left = references[ligand]
                right = checked(Path(candidate['root']) / relative / candidate['phase'] / (ligand + '.npz'))
                if not np.array_equal(left['seeds'], right['seeds']):
                    raise ValueError('Per-attempt seed assignment changed: ' + ligand)
                same = equal_sequences(left, right)
                status_changed = left['status'] != right['status']
                totals['attempts'] += len(same)
                totals['identical_token_sequences'] += int(same.sum())
                totals['different_token_sequences'] += int((~same).sum())
                totals['status_mismatches'] += int(status_changed.sum())
                totals['status_mismatches_with_identical_tokens'] += int((status_changed & same).sum())
                if len(examples) < 10 and not same.all():
                    examples.append({'topology_id': ligand,
                        'first_different_attempts': np.flatnonzero(~same)[:10].tolist()})
        if totals['attempts'] != 1000000:
            raise ValueError('Token comparison lost attempt coverage')
        results.append({'candidate': candidate, **totals, 'examples': examples})
        atomic_json(Path(config['output']), {'reference': reference, 'comparisons': results,
            'state': 'running', 'new_qwen_attempts': 0,
            'note': 'Changed schedules may change sampled tokens. Decoder loss must compare the same codes.'})
        print(json.dumps(results[-1]), flush=True)
    atomic_json(Path(config['output']), {'reference': reference, 'comparisons': results,
        'state': 'complete', 'new_qwen_attempts': 0, 'wall_seconds': time.perf_counter() - began,
        'read_limit_bytes_per_second': read_limit,
        'note': 'Seeded replays are paired controls, not independent draws. Decoder loss compares the same codes.'})


if __name__ == '__main__':
    main()
