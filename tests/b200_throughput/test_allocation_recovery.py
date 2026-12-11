import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from core import atomic_json


@pytest.mark.parametrize('fail', [False, True])
def test_recovery_resumes_original_controller_even_if_new_controller_fails(tmp_path, monkeypatch, fail):
    import recover_engine_allocation as recovery
    atomic_json(tmp_path / 'config-engine.json', {'source_root': str(tmp_path / 'source'),
        'reuse_allocation': True})
    monkeypatch.setattr(sys, 'argv', ['recover', '--root', str(tmp_path), '--job-id', '123',
        '--paused-root', str(tmp_path / 'old'), '--paused-controller-pid', '456'])
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if len(commands) == 1 and fail:
            raise OSError('control step failed')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(recovery.subprocess, 'run', run)
    if fail:
        with pytest.raises(OSError, match='control step failed'):
            recovery.main()
    else:
        recovery.main()
    assert len(commands) == 2
    assert all('--overlap' in command and '--gres=none' in command for command in commands)
    assert 'optimization_engine_campaign.py' in commands[0][-5]
    assert commands[1][-2:] == ['456', str(tmp_path / 'old')]
    receipt = json.loads((tmp_path / 'results/recovery-controller.json').read_text())
    assert receipt['resume_returncode'] == 0
    assert ('controller_error' in receipt) == fail


@pytest.mark.parametrize('reuse', [False, True])
def test_worker_steps_share_recovery_control_resources_only_when_configured(tmp_path, monkeypatch, reuse):
    import optimization_full_campaign as campaign
    config = tmp_path / 'config.json'
    atomic_json(config, {'reuse_allocation': reuse})
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert 'SLURM_TRES_PER_TASK' not in kwargs['env']
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv('SLURM_TRES_PER_TASK', 'cpu=1')
    monkeypatch.setattr(campaign.subprocess, 'run', run)
    campaign.launch(tmp_path, config, 'trial', 'gate')
    assert ('--overlap' in commands[0]) == reuse
    assert '--ntasks=4' in commands[0] and '--gpus-per-task=1' in commands[0]
    assert '--cpus-per-task=16' in commands[0]
