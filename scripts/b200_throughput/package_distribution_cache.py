"""Cache one immutable environment scan during Transformers import only."""
from contextlib import contextmanager
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import time

from core import atomic_json, sha256


def prepare(path):
    began = time.perf_counter()
    mapping = metadata.packages_distributions()
    atomic_json(path, {'python_prefix': sys.prefix, 'python_version': sys.version,
                       'mapping': mapping, 'key_order': list(mapping)})
    return {'path': str(path), 'sha256': sha256(path),
            'native_scan_seconds': time.perf_counter() - began,
            'top_level_modules': len(mapping)}


@contextmanager
def during_tokenizer_import(config):
    if not config.get('cache_package_distributions', False):
        yield
        return
    path = Path(config['package_distribution_cache_path'])
    if sha256(path) != config['package_distribution_cache_sha256']:
        raise ValueError('Package-distribution cache checksum changed')
    payload = json.loads(path.read_text())
    if payload['python_prefix'] != sys.prefix or payload['python_version'] != sys.version:
        raise ValueError('Package-distribution cache belongs to another Python environment')
    mapping = payload['mapping']
    if not isinstance(mapping, dict) or any(not isinstance(k, str) or not isinstance(v, list)
            or not all(isinstance(name, str) for name in v) for k, v in mapping.items()):
        raise ValueError('Invalid package-distribution cache')
    order = payload['key_order']
    if len(order) != len(mapping) or set(order) != set(mapping):
        raise ValueError('Package-distribution cache lost key order')
    mapping = {key: mapping[key] for key in order}
    original = metadata.packages_distributions
    hits = 0

    def cached():
        nonlocal hits
        hits += 1
        return {k: list(v) for k, v in mapping.items()}

    try:
        # The native API returns a fresh mutable mapping on each call. Preserve
        # that ownership contract, then restore the API after this single import.
        metadata.packages_distributions = cached
        yield
    finally:
        metadata.packages_distributions = original
        config['package_distribution_cache_hits'] = hits
