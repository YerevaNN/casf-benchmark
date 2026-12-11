import importlib.util
from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.pilot.qc import kabsch_rmsd


SPEC = importlib.util.spec_from_file_location('precision_audit',Path(__file__).parents[1]/'scripts/audit_loqi_precision_full100.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_batched_kabsch_matches_scalar_and_preserves_inputs():
    rng=np.random.default_rng(17)
    a,b=rng.normal(size=(6,12,3)),rng.normal(size=(4,12,3))
    original=a.copy()
    matrix=audit.rmsd_matrix(a,b)
    for i in range(len(a)):
        for j in range(len(b)):
            assert matrix[i,j] == pytest.approx(kabsch_rmsd(a[i],b[j]),abs=1e-12)
    assert np.array_equal(a,original)


def test_rmsd_excludes_reflections_and_allows_translation_rotation():
    a=np.random.default_rng(2).normal(size=(1,15,3))
    rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    assert audit.rmsd_matrix(a,a@rotation+30)[0,0] < 1e-6
    reflected=a.copy();reflected[:,:,0]*=-1
    assert audit.rmsd_matrix(a,reflected)[0,0] > .1


def test_invalid_coordinates_not_silently_accepted():
    a=np.zeros((2,5,3));a[0,0,0]=np.nan
    with pytest.raises(ValueError):
        audit.rmsd_matrix(a,a)


def test_equal_pool_sizes_and_missing_pool_are_explicit():
    rng=np.random.default_rng(5)
    result=audit.pool_comparison(rng.normal(size=(100,6,3)),rng.normal(size=(30,6,3)))
    assert result['equal_pool_size']==30
    assert result['reference_pairwise']['pairs']==435
    assert audit.pool_comparison(np.empty((0,6,3)),np.zeros((3,6,3)))['assessable'] is False


def test_bootstrap_resamples_paired_ligands_reproducibly():
    a=np.linspace(.5,1,100)
    result=audit.bootstrap_difference(a,a-.02)
    assert result['mean_difference']==pytest.approx(-.02)
    assert result['lower_95']==pytest.approx(-.02)
    assert result==audit.bootstrap_difference(a,a-.02)


def test_cluster_counts_and_bidirectional_coverage():
    a=np.random.default_rng(0).normal(size=(8,5,3))
    result=audit.pool_comparison(a,a+10)
    assert result['ensemble_coverage']['0.5']==dict(reference_by_candidate=1.,candidate_by_reference=1.)
    for counts in result['clusters'].values():
        assert counts['reference']==counts['candidate']
