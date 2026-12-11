import importlib.metadata as metadata
import json
from threading import Event
from types import SimpleNamespace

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


@pytest.mark.parametrize('fault', [None, 'source_changed', 'read_error'])
def test_parallel_native_helpers_preserve_namespace_and_key_order_on_out_of_order_completion(tmp_path, monkeypatch, fault):
    import package_distribution_cache as cache
    source = tmp_path / 'native.py'
    source.write_text('reviewed native metadata source')
    monkeypatch.setattr(metadata, '__file__', str(source))
    monkeypatch.setattr(cache, 'PINNED_METADATA_SHA256', 'changed' if fault == 'source_changed' else sha256(source))
    distributions = [SimpleNamespace(metadata={'Name': name}) for name in ['first', 'second']]
    monkeypatch.setattr(metadata, 'distributions', lambda: iter(distributions))
    second_completed = Event()

    def declared(dist):
        if dist is distributions[0]:
            assert second_completed.wait(3), 'second distribution did not run concurrently'
            if fault == 'read_error': raise OSError('metadata read failed')
            return ['namespace', 'first']
        second_completed.set()
        return []

    # The cluster pins Python 3.12; local repository tests also run on 3.10.
    monkeypatch.setattr(metadata, '_top_level_declared', declared, raising=False)
    monkeypatch.setattr(metadata, '_top_level_inferred', lambda dist: ['namespace', 'second'], raising=False)
    path = tmp_path / 'cache.json'
    if fault:
        with pytest.raises(RuntimeError if fault == 'source_changed' else OSError):
            cache.prepare(path, workers=2)
        assert not path.exists()
    else:
        record = cache.prepare(path, workers=2)
        payload = json.loads(path.read_text())
        assert payload['mapping'] == {'namespace': ['first', 'second'], 'first': ['first'], 'second': ['second']}
        assert payload['key_order'] == ['namespace', 'first', 'second']
        assert record['metadata_workers'] == 2 and record['build_method'] == 'native_helpers_ordered_parallel'


@pytest.mark.parametrize('workers', [0, -1, 1.5, True])
def test_invalid_metadata_worker_count_cannot_create_cache(tmp_path, workers):
    with pytest.raises(ValueError, match='positive integer'):
        prepare(tmp_path / 'cache.json', workers=workers)
    assert not (tmp_path / 'cache.json').exists()
