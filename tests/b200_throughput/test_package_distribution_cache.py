import importlib.metadata as metadata
import json

import pytest

from core import sha256
from package_distribution_cache import during_tokenizer_import, prepare


@pytest.mark.parametrize('fault', [None, 'checksum', 'environment', 'import_exception'])
def test_metadata_cache_preserves_mapping_ownership_and_restores_api(tmp_path, monkeypatch, fault):
    expected = {'torch': ['torch'], 'namespace': ['first', 'second']}
    original = lambda: expected
    monkeypatch.setattr(metadata, 'packages_distributions', original)
    path = tmp_path / 'packages.json'
    record = prepare(path)
    assert record['top_level_modules'] == 2
    config = {'cache_package_distributions': True, 'package_distribution_cache_path': str(path),
              'package_distribution_cache_sha256': record['sha256']}
    if fault in ['checksum', 'environment']:
        payload = json.loads(path.read_text())
        payload['python_prefix'] += '-different'
        path.write_text(json.dumps(payload))
        if fault == 'environment': config['package_distribution_cache_sha256'] = sha256(path)
        with pytest.raises(ValueError):
            with during_tokenizer_import(config): pytest.fail('Invalid cache entered import scope')
    elif fault == 'import_exception':
        with pytest.raises(ImportError):
            with during_tokenizer_import(config): raise ImportError('dependency failed')
    else:
        with during_tokenizer_import(config):
            assert metadata.packages_distributions() == expected
            assert list(metadata.packages_distributions().items()) == list(expected.items())
            copy = metadata.packages_distributions()
            copy['namespace'].append('modified')
            copy['extra'] = []
            assert metadata.packages_distributions() == expected
    assert metadata.packages_distributions is original
