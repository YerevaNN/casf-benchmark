import os
from contextlib import nullcontext

import pytest


@pytest.mark.parametrize('fail', [False, True])
def test_scoped_cache_preserves_native_stat_and_restores_api(tmp_path, monkeypatch, fail):
    import immutable_import_cache as cache
    monkeypatch.setattr(cache.sys, 'prefix', str(tmp_path))
    immutable = tmp_path / 'lib/pkg'
    immutable.mkdir(parents=True)
    path = immutable / 'module.py'
    path.write_text('fixed')
    target = immutable / 'target.py'
    target.symlink_to(path)
    outside = tmp_path / 'mutable'
    outside.write_text('a')
    original = os.lstat
    original_path_stat = cache.imports._path_stat
    expected = original(target)
    config = {'cache_immutable_import_stats': True}
    with pytest.raises(RuntimeError) if fail else nullcontext():
        with cache.during_engine_import(config):
            assert os.lstat(target) == expected
            assert os.lstat(str(target)) == expected
            assert os.path.realpath(target) == str(path)
            assert cache.imports._path_stat(str(path)) == os.stat(path)
            assert cache.imports._path_stat(str(path)) == os.stat(path)
            outside.write_text('longer')
            assert os.lstat(outside).st_size == 6
            assert cache.imports._path_stat(str(outside)).st_size == 6
            missing = immutable / 'new.py'
            with pytest.raises(FileNotFoundError): os.lstat(missing)
            missing.write_text('new')
            assert os.lstat(missing).st_size == 3
            if fail: raise RuntimeError('import failed')
    assert os.lstat is original
    assert cache.imports._path_stat is original_path_stat
    assert config['immutable_import_stat_cache']['hits'] > 0
    assert config['immutable_import_stat_cache']['import_path_hits'] > 0
    assert config['immutable_import_stat_cache']['prefix'] == str(tmp_path / 'lib') + '/'


def test_disabled_cache_keeps_native_function():
    import immutable_import_cache as cache
    original = os.lstat
    with cache.during_engine_import({}): assert os.lstat is original
