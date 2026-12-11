import json

import pytest

from gpu_profile import profile_group
from resident_campaign import charged_attempts, previous_attempts


def test_profile_uses_original_v22_group_without_reordering():
    assert profile_group(['first', 'second', 'third'], 2) == ['first', 'second']
    with pytest.raises(ValueError):
        profile_group(['first'], 2)
    with pytest.raises(ValueError):
        profile_group(['first', 'second', 'third'], 3)


def test_external_budget_counts_failed_reserved_attempts(tmp_path):
    journal = tmp_path / 'workers/rank-0/sessions/v22_profile/generation_budget.jsonl'
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({'key': ['profile', 'ligand', 0, 1000]}) + '\n')
    campaign = {'previously_charged_attempts': 583000,
                'previous_jobs': [{'root': str(tmp_path), 'maximum_new_attempts': 8000}]}
    assert previous_attempts(campaign) == 584000
    campaign['previous_jobs'][0]['maximum_new_attempts'] = 999
    with pytest.raises(ValueError, match='Previous job exceeded'):
        previous_attempts(campaign)


@pytest.mark.parametrize('count', [0, -1])
def test_campaign_rejects_invalid_reservation(tmp_path, count):
    journal = tmp_path / 'workers/rank-0/sessions/test/generation_budget.jsonl'
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({'key': ['profile', 'ligand', 0, count]}) + '\n')
    with pytest.raises(ValueError, match='Invalid generation'):
        charged_attempts(tmp_path)


def test_campaign_rejects_duplicate_reservations(tmp_path):
    journal = tmp_path / 'workers/rank-0/sessions/test/generation_budget.jsonl'
    journal.parent.mkdir(parents=True)
    line = json.dumps({'key': ['profile', 'ligand', 0, 1000]}) + '\n'
    journal.write_text(line * 2)
    with pytest.raises(ValueError, match='duplicate reservations'):
        charged_attempts(tmp_path)
