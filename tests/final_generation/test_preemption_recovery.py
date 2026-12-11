import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def recovery(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / 'scripts/b200_final_generation'
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location('preemption_recovery_test', directory / 'preemption_recovery.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_manifest(tmp_path, module):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'vllm_multiprocessing_method': 'fork'}))
    path = tmp_path / 'manifest.json'
    proof = tmp_path / 'cpu-proof.json'
    proof.write_text(json.dumps({'state': 'passed', 'actual_native_helper_cases_passed': 4}))
    data = {'job_id': 65, 'run_id': 'chembl34-qwen-v22-v4-final',
            'resolved_config': str(config), 'files': {str(config): module.sha256(config), str(proof): module.sha256(proof)},
            'cpu_stale_forwarding_proof': str(proof), 'generation_group_cap': 1,
            'qualification_root': str(tmp_path / 'qualification'),
            'rows_by_rank': {str(n): [{'topology_id': f'ch34_{n}_{i}'} for i in range(2)] for n in range(8)}}
    path.write_text(json.dumps(data))
    return path, data


def fixture_outputs(path, manifest, module):
    logs = Path(manifest['qualification_root']) / 'logs'
    logs.mkdir(parents=True)
    for mode, name in (('native', 'NativeProbeScheduler'), ('fixed', 'FixedProbeScheduler')):
        (logs / (mode + '-test-0.out')).write_text(json.dumps({'preemption_probe_stale_output_seen': True, 'scheduler': name}))
    for mode in ('native', 'fixed'):
        for rank in range(8):
            directory = Path(manifest['qualification_root']) / mode / f'rank-{rank:02d}'
            directory.mkdir(parents=True)
            ids = [r['topology_id'] for r in manifest['rows_by_rank'][str(rank)]]
            for ligand in ids:
                output = directory / (ligand + '.npz')
                np.savez(output, ids=np.arange(3000, dtype=np.int32), offsets=np.arange(1001)*3,
                         status=np.full(1000, 'ok'), coordinates=np.zeros((1000, 1, 3), np.float32),
                         attempt_index=np.arange(1000), seeds=np.arange(1000)+123)
                output.with_suffix('.json').write_text(json.dumps({'attempts': 1000, 'sha256': module.sha256(output)}))
            (directory / 'COMPLETE.json').write_text(json.dumps({'state': 'complete', 'attempts': 2000,
                                                               'generation_group_cap': 1,
                                                               'actual_qualification_scheduler': 'preemption_probe.' + ('NativeProbeScheduler' if mode == 'native' else 'FixedProbeScheduler'),
                                                               'ligands': ids, 'manifest_sha256': module.sha256(path)}))


def test_recovery_refuses_changed_base_config(tmp_path, recovery):
    path, manifest = fixture_manifest(tmp_path, recovery)
    recovery.checked_manifest(path)
    Path(manifest['resolved_config']).write_text('{}')
    with pytest.raises(ValueError, match='provenance file changed'):
        recovery.checked_manifest(path)


def test_receipt_timestamp_refresh_is_allowed_but_payload_changes_are_not(tmp_path, recovery):
    path, manifest = fixture_manifest(tmp_path, recovery)
    receipt = tmp_path / 'receipt.json'
    value = {'verified_at_unix': 1, 'state': 'verified_at_destination',
             'checksums_sha256': 'payload', 'ligand_ids': ['ch34_a']}
    receipt.write_text(json.dumps(value))
    manifest['preserved_receipt_contracts'] = {str(receipt): recovery.receipt_contract_sha256(receipt)}
    path.write_text(json.dumps(manifest))
    value['verified_at_unix'] = 2
    receipt.write_text(json.dumps(value))
    recovery.checked_manifest(path)
    value['ligand_ids'] = ['ch34_b']
    receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='receipt payload or ligand inventory changed'):
        recovery.checked_manifest(path)


def test_native_fixed_comparison_checks_all_tokens_seeds_and_coordinate_bits(tmp_path, recovery):
    path, manifest = fixture_manifest(tmp_path, recovery)
    fixture_outputs(path, manifest, recovery)
    report = recovery.compare(path)
    assert report['paired_attempts'] == report['bitwise_equal_accepted_geometries'] == 16000
    assert report['additional_qualification_attempts'] == 32000
    output = Path(manifest['qualification_root']) / 'fixed/rank-00/ch34_0_0.npz'
    with np.load(output) as data:
        changed = {key: data[key].copy() for key in data.files}
    changed['seeds'][0] += 1
    np.savez(output, **changed)
    output.with_suffix('.json').write_text(json.dumps({'attempts': 1000, 'sha256': recovery.sha256(output)}))
    with pytest.raises(ValueError, match='seeds mismatch'):
        recovery.compare(path)


def test_qualification_requires_actual_native_helper_cpu_proof(tmp_path, recovery):
    path, manifest = fixture_manifest(tmp_path, recovery)
    fixture_outputs(path, manifest, recovery)
    proof = Path(manifest['cpu_stale_forwarding_proof'])
    proof.write_text(json.dumps({'state': 'failed', 'actual_native_helper_cases_passed': 0}))
    manifest['files'][str(proof)] = recovery.sha256(proof)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='native-helper stale-forwarding CPU proof'):
        recovery.compare(path)


def test_recovery_does_not_import_overlay_before_exact_gpu_qualification(tmp_path, recovery, monkeypatch):
    path, manifest = fixture_manifest(tmp_path, recovery)
    directory = Path(manifest['qualification_root'])
    directory.mkdir()
    (directory / 'COMPARISON.json').write_text(json.dumps({'state': 'passed', 'manifest_sha256': 'wrong'}))
    monkeypatch.setattr(recovery, 'load_overlay', lambda *_: pytest.fail('unqualified overlay imported'))
    with pytest.raises(ValueError, match='has not passed GPU qualification'):
        recovery.resume(path, [])


@pytest.mark.parametrize('mode,name', [('native', 'NativeProbeScheduler'), ('fixed', 'FixedProbeScheduler')])
def test_qualification_keeps_v22_import_name_and_binds_declared_class(recovery, monkeypatch, mode, name):
    probe = ModuleType('preemption_probe')
    probe.NativeProbeScheduler = type('NativeProbeScheduler', (), {'__module__': 'preemption_probe'})
    probe.FixedProbeScheduler = type('FixedProbeScheduler', (), {'__module__': 'preemption_probe'})
    monkeypatch.setitem(sys.modules, 'preemption_probe', probe)
    monkeypatch.setitem(sys.modules, 'final_only_scheduler', ModuleType('original'))
    selected = recovery.bind_qualification_scheduler(mode)
    assert selected == 'preemption_probe.' + name
    assert sys.modules['final_only_scheduler'].FinalOnlyAsyncScheduler is getattr(probe, name)


def test_recovery_group_cap_is_local_and_does_not_change_base_worker_file(tmp_path, recovery):
    path = tmp_path / 'worker.py'
    source = 'def group_size_for_budget(*args, **kwargs): return 2\ndef main(): return group_size_for_budget(1000)\n'
    path.write_text(source)
    worker = recovery.load_base_worker({'base_worker': str(path), 'generation_group_cap': 1})
    assert worker.main() == 1
    assert path.read_text() == source
