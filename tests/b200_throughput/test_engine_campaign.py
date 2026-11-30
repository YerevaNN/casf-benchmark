import json
from pathlib import Path
import sys

import pytest

from core import atomic_json, sha256


@pytest.mark.parametrize('outcome', ['pass', 'step_failure', 'incomplete_coverage'])
@pytest.mark.parametrize('host_bundle', [False, True])
@pytest.mark.parametrize('metadata_cache', [False, True])
@pytest.mark.parametrize('queue_size', [None, 32])
def test_only_complete_repeatability_gates_can_start_full_runs(tmp_path, monkeypatch, outcome, host_bundle, metadata_cache, queue_size):
    import optimization_engine_campaign as campaign
    root, previous = tmp_path / 'new', tmp_path / 'previous'
    rows = [{'topology_id': str(i)} for i in range(100)]
    atomic_json(previous / 'resolved/prior.json', {'active_sequences': 2048})
    prior = {'state': 'further_optimization_needed', 'budget': {'new_attempts_total': 1000000},
        'experiments': [{'name': 'prior', 'eligible': True, 'wall_seconds': 800,
            'resolved_config_sha256': sha256(previous / 'resolved/prior.json'),
            'resolved_scheduler': {'active_sequences': 2048, 'async_scheduling': True},
            'decoder': {'name': 'batch256', 'chunk': 256, 'graph': metadata_cache}, 'experiment': {'ligand_group_size': 2}}]}
    atomic_json(previous / 'OPTIMIZATION_REPORT.json', prior)
    atomic_json(root / 'manifest.json', {})
    config = {'optimization_root': str(root), 'previous_optimization_root': str(previous),
        'source_manifest': 'manifest.json', 'source_root': str(tmp_path),
        'deployment_manifest': 'deployment.json', 'primary_hash': 'frozen',
        'validation_topology_ids': [r['topology_id'] for r in rows],
        'cache_package_distributions': metadata_cache,
        'engine_variants': [{'name': 'mp_sync', 'overlap': host_bundle,
            'settings': {'vllm_multiprocessing': True, 'pause_request_admission': True,
                **({'disable_engine_log_stats': True, 'compress_outputs': False,
                    'defer_cuda_init': True, 'vllm_multiprocessing_method': 'fork'}
                   if host_bundle else {'async_scheduling': False})}}]}
    if metadata_cache:
        config['metadata_cache_workers'] = 2 if host_bundle else 1
    native_control = host_bundle and metadata_cache and queue_size is None
    if native_control:
        config['same_engine_native_allocation'] = True
        config['engine_variants'][0]['settings'].update(fast_decode_allocation=True, enable_prefix_caching=False,
                                                      preflight_decoder_memory=True)
    if queue_size is not None:
        config['engine_variants'][0]['ligand_group_size'] = queue_size
        # A newer queue trial may regress: inherit the faster qualified source.
        alternate = tmp_path / 'alternate'
        atomic_json(alternate / 'resolved/prior.json', {'active_sequences': 2048})
        alternative = json.loads(json.dumps(prior))
        alternative['experiments'][0]['wall_seconds'] = 600
        atomic_json(alternate / 'OPTIMIZATION_REPORT.json', alternative)
        config['previous_alternative_roots'] = [str(alternate)]
    atomic_json(root / 'config.json', config)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(sys, 'argv', ['campaign', str(root / 'config.json')])
    monkeypatch.setattr(campaign, 'verify_deployment', lambda *args: None)
    monkeypatch.setattr(campaign, 'read_manifest', lambda *args: rows)
    monkeypatch.setattr(campaign, 'collect_budget', lambda *args: {'new_attempts_total': 200000})
    import package_distribution_cache
    prepared = []

    def prepare(path, workers=1):
        prepared.append((path, workers))
        atomic_json(path, {'frozen': 'native package mapping'})
        return {'path': str(path), 'sha256': sha256(path)}

    monkeypatch.setattr(package_distribution_cache, 'prepare', prepare)
    started = []

    def launch(root, path, name, phase):
        assert phase == 'gate'
        resolved = json.loads(path.read_text())
        assert resolved['active_sequences'] == 2048
        assert resolved['pause_request_admission'] and resolved['async_scheduling'] == host_bundle
        assert resolved['experiment']['overlap'] == host_bundle
        assert resolved['experiment']['ligand_group_size'] == (queue_size or 2)
        if native_control:
            assert resolved['preflight_decoder_chunk'] == 256 and resolved['preflight_decoder_graph'] is metadata_cache
        if metadata_cache:
            assert resolved['package_distribution_cache_sha256'] == sha256(Path(resolved['package_distribution_cache_path']))
            assert resolved['metadata_cache_workers'] == (2 if host_bundle else 1)
        if host_bundle:
            assert resolved['vllm_multiprocessing_method'] == 'fork' and resolved['defer_cuda_init']
            assert resolved['disable_engine_log_stats'] and not resolved['compress_outputs']
        if outcome == 'step_failure':
            return 1, 10.
        for rank in range(4):
            expected = [r['topology_id'] for r in rows[rank::4]]
            atomic_json(root / f'workers/rank-{rank}/results/mp_sync-gate.json', {
                'state': 'passed', 'token_repeat_exact': True, 'ordered_ligand_ids': expected,
                'attempts': 0 if outcome == 'incomplete_coverage' and rank == 2 else len(expected) * (3000 if native_control else 2000),
                'native_allocation_tokens_exact': native_control,
                'engine_precision': [{'gpu_uuid': f'gpu-{rank}'}]})
        return 0, 10.

    monkeypatch.setattr(campaign, 'launch', launch)
    monkeypatch.setattr(campaign.subprocess, 'run', lambda command, **kw: started.append(command))
    if outcome == 'incomplete_coverage':
        with pytest.raises(ValueError, match='coverage'):
            campaign.main()
    else:
        campaign.main()
    if outcome == 'pass':
        assert len(started) == 1
        qualified = json.loads((root / 'qualified-full-config.json').read_text())
        assert qualified['minimum_full_experiments'] == 1
        experiment = qualified['full_experiments'][0]
        selection = json.loads((root / 'results/previous_best.json').read_text())
        assert selection['selected_root'] == str(alternate if queue_size else previous)
        assert experiment['decoder'] == 'batch256' and experiment['ligand_group_size'] == (queue_size or 2)
        assert experiment['settings']['active_sequences'] == 2048
        if metadata_cache:
            assert qualified['package_distribution_cache_path'] == str(root / 'results/package-distributions.json')
    else:
        assert not started and not (root / 'qualified-full-config.json').exists()
        if outcome == 'step_failure':
            assert json.loads((root / 'STATUS.json').read_text())['state'] == 'no_engine_variant_passed'
    assert len(prepared) == int(metadata_cache)
    if metadata_cache:
        assert prepared[0][1] == (2 if host_bundle else 1)


@pytest.mark.parametrize('fault', [None, 'step_failure', 'numerical_failure', 'one_slow_gpu'])
def test_sampler_micro_gate_rejects_incorrect_or_unhelpful_kernels_before_generation(tmp_path, monkeypatch, fault):
    import optimization_engine_campaign as campaign
    root, previous = tmp_path / 'new', tmp_path / 'previous'
    rows = [{'topology_id': str(i)} for i in range(100)]
    atomic_json(previous / 'resolved/prior.json', {})
    atomic_json(previous / 'OPTIMIZATION_REPORT.json', {'state': 'further_optimization_needed',
        'budget': {'new_attempts_total': 1000000}, 'experiments': [{'name': 'prior',
            'eligible': True, 'wall_seconds': 800, 'resolved_scheduler': {},
            'resolved_config_sha256': sha256(previous / 'resolved/prior.json'),
            'decoder': {'name': 'batch256'}, 'experiment': {'ligand_group_size': 2}}]})
    atomic_json(root / 'manifest.json', {})
    config = {'optimization_root': str(root), 'previous_optimization_root': str(previous),
        'source_manifest': 'manifest.json', 'source_root': str(tmp_path), 'deployment_manifest': 'old.json',
        'primary_hash': 'frozen', 'validation_topology_ids': [r['topology_id'] for r in rows],
        'sampler_micro_gate': True, 'engine_variants': [{'name': 'masked', 'settings': {}}]}
    atomic_json(root / 'config.json', config)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(sys, 'argv', ['campaign', str(root / 'config.json')])
    monkeypatch.setattr(campaign, 'verify_deployment', lambda *a: None)
    monkeypatch.setattr(campaign, 'read_manifest', lambda *a: rows)
    monkeypatch.setattr(campaign, 'collect_budget', lambda *a: {'new_attempts_total': 0})
    phases = []

    def launch(root, path, name, phase):
        phases.append(phase)
        if phase == 'gate' or fault == 'step_failure': return 1, 1.
        assert phase == 'micro' and json.loads(path.read_text())['defer_cuda_init'] is False
        for rank in range(4):
            atomic_json(root / f'workers/rank-{rank}/results/sampler-micro.json', {
                'state': 'passed', 'new_qwen_attempts': 0,
                'checks': [{'exact_token_match': fault != 'numerical_failure'}] * 30,
                'measurements': [{'rows': 2048, 'mode': 'clustered',
                    'speedup': 1.04 if fault == 'one_slow_gpu' and rank == 2 else 1.5}]})
        return 0, 1.

    monkeypatch.setattr(campaign, 'launch', launch)
    if fault == 'numerical_failure':
        with pytest.raises(ValueError, match='numerical coverage'): campaign.main()
    else:
        campaign.main()
        report = json.loads((root / 'SAMPLER_MICRO_REPORT.json').read_text())
        assert report['passed'] == (fault is None)
    assert phases == (['micro', 'gate'] if fault is None else ['micro'])
    assert not (root / 'qualified-full-config.json').exists()
