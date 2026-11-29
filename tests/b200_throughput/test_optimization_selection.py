import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from core import atomic_json


def test_full_selection_leaves_room_for_qwen_when_replay_graph_pool_is_large(tmp_path, monkeypatch):
    import optimization_full_campaign as campaign
    graph = {'variant': {'name': 'graph256', 'graph': True, 'chunk': 256},
             'workers': [{'peak_gpu_bytes': 100}], 'eligible': True, 'max_worker_wall_seconds': 1}
    eager = {'variant': {'name': 'batch256', 'graph': False, 'chunk': 256},
             'workers': [{'peak_gpu_bytes': 1}], 'eligible': True, 'max_worker_wall_seconds': 2}
    atomic_json(tmp_path / 'results/decoder_selection.json', {'selected': graph, 'variants': [graph, eager]})
    atomic_json(tmp_path / 'manifest.json', {})
    config = {'optimization_root': str(tmp_path), 'source_root': str(tmp_path),
              'source_manifest': 'manifest.json', 'deployment_manifest': 'old.json',
              'maximum_decoder_graph_bytes': 32, 'minimum_full_experiments': 7,
              'full_experiments': [{'name': 'trial', 'ligand_group_size': 1, 'overlap': False}]}
    atomic_json(tmp_path / 'config.json', config)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(sys, 'argv', ['campaign.py', str(tmp_path / 'config.json')])
    monkeypatch.setattr(campaign, 'verify_deployment', lambda *args: None)

    def launch(*args):
        raise RuntimeError('stop before GPU work')

    monkeypatch.setattr(campaign, 'launch', launch)
    with pytest.raises(RuntimeError, match='stop before GPU work'):
        campaign.main()
    selection = json.loads((tmp_path / 'results/full_decoder_selection.json').read_text())
    resolved = json.loads((tmp_path / 'resolved/trial.json').read_text())
    assert selection['selected']['variant']['name'] == 'batch256'
    assert not resolved['decoder_graph'] and resolved['decoder_chunk'] == 256
