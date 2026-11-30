"""Gate engine-process alternatives, then measure qualified full-million runs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from campaign import verify_deployment
from core import atomic_json, read_manifest, sha256
from optimization_full_campaign import collect_budget, launch


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    root = Path(config['optimization_root'])
    eligible, histories = [], []
    for previous in map(Path, [config['previous_optimization_root'], *config.get('previous_alternative_roots', [])]):
        path = previous / 'OPTIMIZATION_REPORT.json'
        if not path.exists():
            histories.append({'root': str(previous), 'state': 'no_full_report'})
            continue
        prior = json.loads(path.read_text())
        histories.append({'root': str(previous), 'state': prior['state'], 'report_sha256': sha256(path)})
        if any(row.get('goal_reached') for row in prior['experiments']):
            atomic_json(root / 'STATUS.json', {'state': 'skipped_existing_target', 'previous_root': str(previous)})
            return
        if prior['state'] != 'further_optimization_needed':
            continue
        eligible.extend((previous, prior, row) for row in prior['experiments'] if row.get('eligible'))
    if not eligible:
        raise ValueError('No eligible terminal previous full run to establish scheduler settings')
    previous, prior, best = min(eligible, key=lambda item: item[2].get(
        'wall_seconds_including_metadata_cache_preparation', item[2]['wall_seconds']))
    manifest = json.loads((root / config['source_manifest']).read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError('Frozen engine-trial payload changed: ' + name)
    verify_deployment(Path(config['source_root']), config['deployment_manifest'])
    atomic_json(root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json'), {'code': manifest})
    if sha256(previous / 'resolved' / (best['name'] + '.json')) != best['resolved_config_sha256']:
        raise ValueError('Selected previous scheduler configuration changed')
    atomic_json(root / 'results/previous_best.json', {'report_sha256': sha256(previous / 'OPTIMIZATION_REPORT.json'),
        'previous_attempts': prior['budget']['new_attempts_total'], 'selected_root': str(previous),
        'considered_sources': histories, 'selected': best})
    if config.get('cache_package_distributions') or best['resolved_scheduler'].get('cache_package_distributions'):
        from package_distribution_cache import prepare
        metadata_workers = config.get('metadata_cache_workers', best['resolved_scheduler'].get('metadata_cache_workers', 1))
        path = root / 'results/package-distributions.json'
        cache = prepare(path) if metadata_workers == 1 else prepare(path, workers=metadata_workers)
        atomic_json(root / 'results/package-distribution-cache-preparation.json', cache)
        config.update(cache_package_distributions=True, package_distribution_cache_path=cache['path'],
                      package_distribution_cache_sha256=cache['sha256'], metadata_cache_workers=metadata_workers)
    rows = read_manifest(Path(config['source_root']) / 'inputs/primary_1k.csv', config['primary_hash'])
    panel = set(config['validation_topology_ids'])
    if len(panel) < 100 or not panel <= {row['topology_id'] for row in rows}:
        raise ValueError('Engine repeatability panel lost frozen ligand coverage')
    if config.get('sampler_micro_gate'):
        resolved = {**config, **best['resolved_scheduler'], **config['engine_variants'][0]['settings'],
                    'defer_cuda_init': False,
                    'environment_tag': 'sampler-micro'}
        path = root / 'resolved/sampler-micro.json'
        atomic_json(path, resolved)
        atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': 'sampler_micro',
            'kind': 'kernel_equivalence_and_timing', 'job_id': os.environ['SLURM_JOB_ID'],
            'updated_at': time.time()})
        code, seconds = launch(root, path, 'sampler', 'micro')
        reports = []
        if code == 0:
            for rank in range(4):
                report = json.loads((root / 'workers' / f'rank-{rank}' /
                                     'results/sampler-micro.json').read_text())
                if (report['state'] != 'passed' or report['new_qwen_attempts'] != 0
                        or len(report['checks']) < 30 or not all(c['exact_token_match'] for c in report['checks'])):
                    raise ValueError('Sampler microbenchmark lost numerical coverage')
                reports.append(report)
        # Require a measured gain on every GPU at the production request count.
        passed = code == 0 and all(next(m['speedup'] for m in report['measurements']
            if m['rows'] == 2048 and m['mode'] == 'clustered') >= 1.05 for report in reports)
        atomic_json(root / 'SAMPLER_MICRO_REPORT.json', {'passed': passed, 'returncode': code,
            'wall_seconds': seconds, 'workers': reports, 'new_qwen_attempts': 0,
            'note': 'Isolated post-top-k sampler timings, not full-million generation speedups.'})
        if not passed:
            atomic_json(root / 'STATUS.json', {'state': 'sampler_micro_rejected',
                'job_id': os.environ['SLURM_JOB_ID'], 'new_qwen_attempts': 0})
            return
    qualified, gates = [], []
    for variant in config['engine_variants']:
        name = variant['name']
        settings = {**best['resolved_scheduler'], **variant['settings']}
        if settings.get('fast_decode_allocation') and settings.get('enable_prefix_caching', True):
            raise ValueError('Fast allocation requires prefix caching disabled')
        experiment = {'name': name, 'decoder': best['decoder']['name'],
            'ligand_group_size': variant.get('ligand_group_size', best['experiment']['ligand_group_size']),
            'overlap': variant.get('overlap', False),
            'settings': settings}
        resolved = {**config, **settings, 'gate_name': name + '-gate',
                    'environment_tag': name + '-gate', 'experiment': experiment}
        if resolved.get('preflight_decoder_memory'):
            if best['decoder']['graph']:
                raise ValueError('Joint memory recovery preflight requires the buffered eager decoder')
            resolved['preflight_decoder_chunk'] = best['decoder']['chunk']
        if variant.get('require_prior_token_match'):
            phase = best['name'] + '-gate-first'
            prior_gate = json.loads((previous / 'ENGINE_GATE_REPORT.json').read_text())
            gate = next(g for g in prior_gate['gates'] if g['name'] == best['name'])
            if not gate['eligible_for_full_run']:
                raise ValueError('Native sampler reference gate was not eligible')
            hashes = {c['topology_id']: c['sha256'] for worker in gate['workers']
                      for c in worker['captures'] if c['phase'] == phase}
            if set(hashes) != panel:
                raise ValueError('Native sampler token reference lost the validation panel')
            resolved.update(reference_gate_root=str(previous), reference_gate_phase=phase,
                            reference_gate_hashes=hashes)
        path = root / 'resolved' / (name + '-gate.json')
        atomic_json(path, resolved)
        atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': name, 'kind': 'seed_repeat_gate',
            'job_id': os.environ['SLURM_JOB_ID'], 'updated_at': time.time()})
        code, seconds = launch(root, path, name, 'gate')
        result = {'name': name, 'returncode': code, 'gate_wall_seconds': seconds,
                  'resolved_config_sha256': sha256(path), 'eligible_for_full_run': False}
        if code == 0:
            workers = []
            for rank in range(4):
                expected = [r['topology_id'] for r in rows[rank::4] if r['topology_id'] in panel]
                worker = json.loads((root / 'workers' / f'rank-{rank}' / 'results' /
                                     (resolved['gate_name'] + '.json')).read_text())
                native_allocation = resolved.get('same_engine_native_allocation', False)
                if (worker['state'] != 'passed' or not worker['token_repeat_exact']
                        or worker['ordered_ligand_ids'] != expected
                        or worker['attempts'] != len(expected) * (3000 if native_allocation else 2000)
                        or (native_allocation and not worker.get('native_allocation_tokens_exact'))
                        or (variant.get('require_prior_token_match') and not worker['prior_engine_tokens_exact'])):
                    raise ValueError('Seeded engine gate coverage or repeatability changed')
                workers.append(worker)
            if len({worker['engine_precision'][0]['gpu_uuid'] for worker in workers}) != 4:
                raise ValueError('Seeded engine gate does not own four distinct GPUs')
            result.update({'eligible_for_full_run': True, 'workers': workers,
                           'attempts': sum(worker['attempts'] for worker in workers)})
            qualified.append(experiment)
        gates.append(result)
        atomic_json(root / 'ENGINE_GATE_REPORT.json', {'gates': gates, 'budget': collect_budget(root),
            'previous_root': str(previous), 'updated_at': time.time()})
    if not qualified:
        atomic_json(root / 'STATUS.json', {'state': 'no_engine_variant_passed', 'job_id': os.environ['SLURM_JOB_ID']})
        return
    config.update({'full_experiments': qualified, 'minimum_full_experiments': len(qualified)})
    path = root / 'qualified-full-config.json'
    atomic_json(path, config)
    subprocess.run([sys.executable, str(Path(__file__).with_name('optimization_full_campaign.py')),
                    str(path)], check=True)


if __name__ == '__main__':
    main()
