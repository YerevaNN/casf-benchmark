"""Cache one immutable environment scan during Transformers import only."""
from contextlib import contextmanager
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import time

from core import atomic_json, sha256

PINNED_METADATA_SHA256 = '873ff461b8e216bc55ad9956d13dabfe35ff2ba13701ede97837884994dbc9fa'


def parallel_packages_distributions(workers):
    if sha256(Path(metadata.__file__)) != PINNED_METADATA_SHA256:
        raise RuntimeError('Native metadata helpers changed; re-review parallel cache preparation')

    def entries(dist):
        # Use the exact native inference and Name lookup. executor.map yields
        # distributions in input order even when file reads finish out of order.
        return [(pkg, dist.metadata['Name']) for pkg in
                metadata._top_level_declared(dist) or metadata._top_level_inferred(dist)]

    mapping = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for rows in executor.map(entries, metadata.distributions()):
            for pkg, name in rows:
                mapping[pkg].append(name)
    return dict(mapping)


def prepare(path, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError('Metadata preparation requires a positive integer worker count')
    began = time.perf_counter()
    mapping = metadata.packages_distributions() if workers == 1 else parallel_packages_distributions(workers)
    atomic_json(path, {'python_prefix': sys.prefix, 'python_version': sys.version,
                       'mapping': mapping, 'key_order': list(mapping)})
    return {'path': str(path), 'sha256': sha256(path),
            'native_scan_seconds': time.perf_counter() - began,
            'top_level_modules': len(mapping), 'metadata_workers': workers,
            'build_method': 'native_serial' if workers == 1 else 'native_helpers_ordered_parallel'}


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
