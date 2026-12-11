import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from campaign import audit_outputs, check_gpu_assignment, collect_budget
from core import Budget, Topology, atomic_json, sha256, store_ligand
from orchestration import aggregate_stage, choose_screen, partition, worker_limits


def test_campaign_launches_workers_from_its_verified_code_directory(tmp_path, monkeypatch):
    import campaign
    config_path = tmp_path / 'config-v3.json'
    config = {'root': str(tmp_path), 'world_size': 4, 'validation_config_sha256': 'validated', 'validation_job_id': 123}
    atomic_json(config_path, config)
    atomic_json(tmp_path / 'results/decoder-selection.json', {'validation_config_sha256': 'validated', 'job_id': '123'})
    for kind in ['hf', 'vllm']:
        atomic_json(tmp_path / 'results' / ('validate_' + kind + '.json'), {'workers': [{'decoder_implementation_sha256': sha256(Path(campaign.__file__).parent / 'models.py')}]})
    monkeypatch.setattr(sys, 'argv', ['campaign.py', str(config_path)])
    monkeypatch.setenv('SLURM_NTASKS', '4')
    monkeypatch.setenv('SLURM_JOB_ID', '456')
    monkeypatch.setattr(campaign, 'verify_deployment', lambda *args: None)
    monkeypatch.setattr(campaign, 'mirror_outputs', lambda *args: None)
    monkeypatch.setattr(campaign, 'collect_budget', lambda *args: {})
    calls = []

    def launch(command, env):
        calls.append(command)
        raise RuntimeError('checked launch; no GPU work')

    monkeypatch.setattr(campaign.subprocess, 'run', launch)
    with pytest.raises(RuntimeError, match='checked launch'):
        campaign.main()
    assert calls[0][-3:] == [str(Path(campaign.__file__).resolve().parent / 'slot.sh'), str(config_path), 'hf_full']
    assert '--ntasks=4' in calls[0] and '--gpus-per-task=1' in calls[0]


@pytest.mark.parametrize('count,per_gpu', [(1000, 250), (100, 25)])
def test_four_gpu_assignment_has_no_duplicates_or_extra_ligands(count, per_gpu):
    ids = list(range(count))
    shards = [partition(ids, rank, 4) for rank in range(4)]
    assert [len(s) for s in shards] == [per_gpu] * 4
    combined = [item for shard in shards for item in shard]
    assert len(combined) == len(set(combined)) == count
    assert sorted(combined) == ids


def test_four_budgets_preserve_the_original_total(tmp_path):
    limits = {'smoke': 1024, 'hf_full': 1000000, 'candidate_full': 1000000, 'screen_control': 100000, 'screen_a2': 100000, 'screen_a4': 100000}
    local = worker_limits(limits, 4)
    for rank in range(4):
        budget = Budget(tmp_path / 'workers' / f'rank-{rank}' / 'generation_budget.json', local)
        for stage, count in local.items():
            budget.reserve(stage, 'reserved-work', 0, count)
        with pytest.raises(RuntimeError, match='budget exceeded'):
            budget.reserve('smoke', 'extra', 0, 1)
    combined = collect_budget(tmp_path, {'world_size': 4, 'budget_limits': limits})
    assert combined['counts'] == limits
    assert combined['total_new_attempts'] == 2301024


def worker_report(rank, eligible=True, cap=2):
    return {'attempts': 250000, 'successes': 249000, 'failure_counts': {'parse_error': 1000}, 'cap': cap, 'started_at_unix': 10 + rank, 'finished_at_unix': 110 + rank, 'eligible': eligible, 'parity_passed': eligible, 'coordinate_max_difference': 0., 'minimum_free_vram_fraction': .1}


def test_node_throughput_uses_total_work_and_complete_wall_time():
    reports = [worker_report(rank) for rank in range(4)]
    combined = aggregate_stage('hf_full', reports, 1000, 1000000)
    assert combined['successful_conformers_per_second'] == 996
    assert combined['node_inflight_upper_bound'] == 8
    assert combined['gpu_seconds_allocated'] == 4000
    assert combined['generation_to_final_commit_span_seconds'] == 103
    assert combined['failure_counts'] == {'parse_error': 4000}


def test_one_ineligible_gpu_disqualifies_the_mode():
    reports = [worker_report(rank, eligible=rank != 3, cap=4) for rank in range(4)]
    combined = aggregate_stage('screen_a4', reports, 200, 1000000)
    assert not combined['eligible'] and not combined['parity_passed']


def test_choose_one_shared_mode_and_prefer_two_slots_for_tiny_gain():
    def screen(cap, wall, eligible=True):
        return {'cap': cap, 'wall_seconds': wall, 'successful_conformers_per_second': 100000 / wall, 'eligible': eligible}
    control, a2, a4 = screen(1, 100), screen(2, 90), screen(4, 89)
    assert choose_screen([control, a2, a4], .02) is a2
    assert choose_screen([control, a2, screen(4, 10, False)], .02) is a2


def test_node_audit_rejects_corrupt_committed_outputs(tmp_path):
    manifest = tmp_path / 'inputs/primary_1k.csv'
    manifest.parent.mkdir()
    manifest.write_text('topology_id\n' + ''.join(f'ligand{i}\n' for i in range(8)))
    config = {'world_size': 4, 'primary_hash': sha256(manifest), 'attempts_per_ligand': 2}
    for rank in range(4):
        base = tmp_path / 'workers' / f'rank-{rank}' / 'results'
        for i in partition(list(range(8)), rank, 4):
            top = Topology({'topology_id': f'ligand{i}', 'generator_prompt_smiles': 'C'}, ('[C]',), (0,), ('[C]',), '')
            store_ligand(base / 'hf_full', top, [[1], [2]], ['ok', 'ok'], np.zeros((2, 1, 3), np.float32), {}, 42)
        report = {'attempts': 4, 'successes': 4, 'eligible': True}
        atomic_json(base / 'hf_full-timing.json', report)
        atomic_json(base / 'hf_full/COMPLETE.json', report)
    reports, ids = audit_outputs(tmp_path, config, 'hf_full')
    assert len(reports) == 4 and ids == [f'ligand{i}' for i in range(8)]
    (tmp_path / 'workers/rank-0/results/hf_full/ligand0.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum mismatch'):
        audit_outputs(tmp_path, config, 'hf_full')


def test_gpu_binding_must_be_distinct_and_stable_across_phases(tmp_path):
    for phase in ['smoke_hf', 'hf_full']:
        for rank in range(4):
            atomic_json(tmp_path / 'workers' / f'rank-{rank}' / 'results' / ('environment-' + phase + '.json'), {'gpu_uuid': f'GPU-{rank}', 'visible_devices': str(rank)})
    first = check_gpu_assignment(tmp_path, 'smoke_hf', 4, None)
    assert check_gpu_assignment(tmp_path, 'hf_full', 4, first) == first
    path = tmp_path / 'workers/rank-3/results/environment-hf_full.json'
    atomic_json(path, {'gpu_uuid': 'GPU-0', 'visible_devices': '0'})
    with pytest.raises(ValueError, match='distinct GPUs'):
        check_gpu_assignment(tmp_path, 'hf_full', 4, first)
    atomic_json(path, {'gpu_uuid': 'GPU-99', 'visible_devices': '3'})
    with pytest.raises(ValueError, match='changed between phases'):
        check_gpu_assignment(tmp_path, 'hf_full', 4, first)
