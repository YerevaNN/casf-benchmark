"""Exercise queue ownership, ordered commits and errors using no model work."""
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np

from core import Budget, Topology
import run


class Memory:
    total, minimum_free = 1000, 500
    def start(self):
        pass
    def stop(self):
        return .5


class Engine:
    def generate(self, top, begin, count):
        return [[int(top.row['topology_id'][-1]), i] for i in range(begin, begin + count)]


class Parser:
    def batch(self, ids, top, direct=True):
        if top.row['topology_id'] == 'ligand0':
            time.sleep(.03)  # Later CPU work can finish before this first ligand.
        return [('parse_error' if i == 2 else 'ok', row) for i, row in enumerate(ids)], .03


class Decoder:
    def batched(self, top, parsed):
        status = [p[0] for p in parsed]
        xyz = np.ones((len(parsed), 1, 3), np.float32)
        xyz[2] = np.nan
        return status, xyz, {'decode_seconds': .001, 'decoder_chunks': [4, 1]}


def exercise(root, cap, fail=False):
    tops = [Topology({'topology_id': f'ligand{i}', 'generator_prompt_smiles': 'C'}, ('[C]',), (0,), ('[C]',), '') for i in range(3)]
    config = {'attempts_per_ligand': 6, 'seed_base': 42, 'parser_workers': 2, 'storage_workers': 1, 'minimum_free_vram_fraction': .05, 'storage_floor_bytes': 0}
    budget = Budget(root / 'budget.json', {'test': 18})
    original = run.store_ligand
    def store(*args, **kwargs):
        time.sleep(.02)
        if fail:
            raise OSError('Deliberate storage error')
        return original(*args, **kwargs)
    with patch.object(run, 'DeviceMemory', Memory), patch.object(run.torch.cuda, 'reset_peak_memory_stats'), patch.object(run.torch.cuda, 'max_memory_allocated', return_value=0), patch.object(run.torch.cuda, 'mem_get_info', return_value=(500, 1000)), patch.object(run, 'store_ligand', store):
        try:
            result = run.run_variant(root, tops, Engine(), Decoder(), Parser(), config, budget, 'test', cap)
        except OSError:
            if not fail:
                raise
            assert not (root / 'results/test/COMPLETE.json').exists()
            assert budget.state['counts']['test'] <= 18
            return
    assert not fail
    assert result['attempts'] == 18 and result['successes'] == 15
    assert result['max_global_inflight'] <= cap
    assert budget.state['counts']['test'] == 18
    for i in range(3):
        with np.load(root / f'results/test/ligand{i}.npz', allow_pickle=False) as d:
            assert d['status'].tolist() == ['ok', 'ok', 'parse_error', 'ok', 'ok', 'ok']
            assert d['attempt_index'].tolist() == list(range(6))


def main():
    for cap in [1, 2, 4]:
        with tempfile.TemporaryDirectory() as directory:
            exercise(Path(directory), cap)
    with tempfile.TemporaryDirectory() as directory:
        exercise(Path(directory), 2, fail=True)
    print(json.dumps({'passed': True, 'global_caps': [1, 2, 4], 'out_of_order_cpu': True, 'mixed_attempt_outcomes': True, 'writer_error_no_complete_marker': True, 'new_qwen_attempts': 0}))


if __name__ == '__main__':
    main()
