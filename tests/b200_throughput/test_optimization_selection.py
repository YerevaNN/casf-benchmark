import json
from pathlib import Path
import sys
from types import SimpleNamespace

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
              'optimization_worker_limits': {'prior-repeat-gate': 33000},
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
    assert resolved['optimization_worker_limits'] == {'prior-repeat-gate': 33000, 'trial': 250000}


def test_overlap_reuses_exact_best_scheduler_without_leftover_capture_sizes(tmp_path, monkeypatch):
    import optimization_full_campaign as campaign
    eager = {'variant': {'name': 'batch32', 'graph': False, 'chunk': 32},
             'workers': [{'peak_gpu_bytes': 1}], 'eligible': True, 'max_worker_wall_seconds': 2}
    atomic_json(tmp_path / 'results/decoder_selection.json', {'selected': eager, 'variants': [eager]})
    atomic_json(tmp_path / 'manifest.json', {})
    config = {'optimization_root': str(tmp_path), 'source_root': str(tmp_path),
        'source_manifest': 'manifest.json', 'deployment_manifest': 'old.json',
        'maximum_decoder_graph_bytes': 32, 'minimum_full_experiments': 7,
        'active_sequences': 512, 'max_model_len': 4096, 'gpu_memory_utilization': .7,
        'target_full_seconds': .001, 'hf_baseline_seconds': 100, 'previous_candidate_seconds': 50,
        'preferred_coordinate_atol': .01, 'permissive_coordinate_atol': .05,
        'reference_valid_fraction': .99, 'valid_fraction_drop_limit': .001,
        'full_experiments': [
            {'name': 'first', 'ligand_group_size': 1, 'overlap': False},
            {'name': 'overlap', 'ligand_group_size': 2, 'overlap': True, 'reuse_best_schedule': True,
             'settings': {'active_sequences': 2048, 'max_num_batched_tokens': 16384,
                          'cudagraph_capture_sizes': [1, 512, 2048]}}]}
    atomic_json(tmp_path / 'config.json', config)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(sys, 'argv', ['campaign.py', str(tmp_path / 'config.json')])
    monkeypatch.setattr(campaign, 'verify_deployment', lambda *args: None)
    monkeypatch.setattr(campaign, 'full_receipts', lambda *args: (
        [{'successes': 1000000, 'failure_counts': {}}], ['a', 'b', 'c', 'd']))
    monkeypatch.setattr(campaign, 'collect_loss', lambda *args: {'max_abs_difference': 0.,
        'status_mismatches': 0, 'finite_masks_equal': True, 'robust_chiral_volume_sign_flips': 0})

    def launch(root, path, name, phase):
        if name == 'overlap':
            raise RuntimeError('checked reused config')
        return 0, 1.

    monkeypatch.setattr(campaign, 'launch', launch)
    with pytest.raises(RuntimeError, match='checked reused config'):
        campaign.main()
    resolved = json.loads((tmp_path / 'resolved/overlap.json').read_text())
    assert resolved['active_sequences'] == 512 and resolved['max_model_len'] == 4096
    assert resolved['experiment']['ligand_group_size'] == 1
    assert 'cudagraph_capture_sizes' not in resolved
    assert 'max_num_batched_tokens' not in resolved


@pytest.mark.parametrize('cached', [False, True])
def test_strict_goal_counts_metadata_preparation_in_addition_to_cold_phase(tmp_path, monkeypatch, cached):
    import optimization_full_campaign as campaign
    proof = {'variant': {'name': 'batch256', 'graph': False, 'chunk': 256},
             'workers': [{'peak_gpu_bytes': 1}], 'eligible': True, 'max_worker_wall_seconds': 2}
    atomic_json(tmp_path / 'results/decoder_selection.json', {'selected': proof, 'variants': [proof]})
    atomic_json(tmp_path / 'manifest.json', {})
    atomic_json(tmp_path / 'results/package-distribution-cache-preparation.json',
                {'sha256': 'frozen', 'native_scan_seconds': .5})
    config = {'optimization_root': str(tmp_path), 'source_root': str(tmp_path),
        'source_manifest': 'manifest.json', 'deployment_manifest': 'old.json',
        'maximum_decoder_graph_bytes': 32, 'minimum_full_experiments': 1,
        'cache_package_distributions': cached, 'package_distribution_cache_sha256': 'frozen',
        'target_full_seconds': 1.2, 'hf_baseline_seconds': 100, 'previous_candidate_seconds': 50,
        'preferred_coordinate_atol': .01, 'permissive_coordinate_atol': .05,
        'reference_valid_fraction': .99, 'valid_fraction_drop_limit': .001,
        'full_experiments': [{'name': 'trial', 'ligand_group_size': 2, 'overlap': False}]}
    atomic_json(tmp_path / 'config.json', config)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(sys, 'argv', ['campaign', str(tmp_path / 'config.json')])
    monkeypatch.setattr(campaign, 'verify_deployment', lambda *a: None)
    monkeypatch.setattr(campaign, 'full_receipts', lambda *a: (
        [{'successes': 1000000, 'failure_counts': {}}], ['a', 'b', 'c', 'd']))
    monkeypatch.setattr(campaign, 'collect_loss', lambda *a: {'max_abs_difference': 0.,
        'status_mismatches': 0, 'finite_masks_equal': True, 'robust_chiral_volume_sign_flips': 0})
    monkeypatch.setattr(campaign, 'launch', lambda *a: (0, 1.))
    times = iter([0., 1.])
    monkeypatch.setattr(campaign, 'time', SimpleNamespace(perf_counter=lambda: next(times), time=campaign.time.time))
    campaign.main()
    report = json.loads((tmp_path / 'OPTIMIZATION_REPORT.json').read_text())
    row = report['experiments'][0]
    assert row['wall_seconds'] == 1.
    assert row['wall_seconds_including_metadata_cache_preparation'] == (1.5 if cached else 1.)
    assert row['goal_reached'] == (not cached)
