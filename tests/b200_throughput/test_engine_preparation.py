import json
import sys

import pytest

from core import atomic_json


@pytest.mark.parametrize('profile', [False, True])
def test_parallel_metadata_cli_activates_cache_without_changing_the_qualified_engine(tmp_path, monkeypatch, profile):
    import prepare_engine_optimization as preparation
    template = '/mnt/fs2/casf-chembl34/experiments/qwen-throughput-optimization-v2'
    atomic_json(tmp_path / 'optimization-full-v2/config-full.json', {
        'optimization_root': template, 'validation_topology_ids': list(map(str, range(112)))})
    launch = tmp_path / 'optimization-full-v2/code-full/optimization_full_launch.sbatch'
    launch.parent.mkdir(parents=True)
    launch.write_text('#!/bin/bash\n#SBATCH --time=08:00:00\n' + template + '/config-full.json\n')
    deployment = tmp_path / 'deployment/code'
    deployment.mkdir(parents=True)
    for name in ['shared_storage_env.sh', 'toolchain_env.sh']:
        (deployment / name).write_text('#!/bin/bash\n')
    atomic_json(tmp_path / 'optimization-results/results/decoder_selection.json', {'selected': 'qualified'})
    stage = tmp_path / 'stage'
    monkeypatch.setattr(sys, 'argv', ['prepare', '--stage', str(stage), '--metadata-workers', '8',
        '--previous-root', '/mnt/fs2/casf-chembl34/experiments/qwen-throughput-optimization-v14',
        *(['--profile-engine-group'] if profile else [])])
    preparation.main()
    config = json.loads((stage / 'config-engine.json').read_text())
    assert config['cache_package_distributions'] is True
    assert config['metadata_cache_workers'] == 8
    assert config['profile_engine_group'] == profile
    assert len(config['engine_variants']) == 1
    variant = config['engine_variants'][0]
    assert variant['settings'] == {'metadata_cache_workers': 8}
    assert variant['require_prior_token_match'] is True
    assert config['optimization_worker_limits'][variant['name']] == 250000
