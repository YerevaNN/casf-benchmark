"""Avoid repeating successful lstat calls inside the unchanged Python environment."""
from contextlib import contextmanager
from functools import lru_cache
import importlib._bootstrap_external as imports
import os
import sys


@contextmanager
def during_engine_import(config):
    if not config.get('cache_immutable_import_stats', False):
        yield
        return
    prefix = sys.prefix.rstrip('/') + '/lib/'
    original = os.lstat
    original_path_stat = imports._path_stat

    def immutable(path):
        return isinstance(path, str) and path.startswith(prefix) and '/..' not in path

    @lru_cache(maxsize=32768)
    def cached(path):
        # Exceptions are not cached. Newly created files retain native behavior.
        return original(path)

    @lru_cache(maxsize=32768)
    def cached_path_stat(path):
        return original_path_stat(path)

    def path_stat(path):
        return cached_path_stat(path) if immutable(path) else original_path_stat(path)

    def lstat(path, *, dir_fd=None):
        if isinstance(path, int):
            return original(path, dir_fd=dir_fd)
        value = os.fspath(path)
        if dir_fd is None and immutable(value):
            return cached(value)
        return original(path, dir_fd=dir_fd)

    try:
        os.lstat = lstat
        imports._path_stat = path_stat
        yield
    finally:
        os.lstat = original
        imports._path_stat = original_path_stat
        info = cached.cache_info()
        config['immutable_import_stat_cache'] = {'hits': info.hits, 'misses': info.misses,
            'maxsize': info.maxsize, 'prefix': prefix,
            'import_path_hits': cached_path_stat.cache_info().hits,
            'import_path_misses': cached_path_stat.cache_info().misses}
