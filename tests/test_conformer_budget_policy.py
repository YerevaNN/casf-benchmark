from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from casf_benchmark.cli.analyze_conformer_budget_policy import (
    Policy,
    allocation_variants,
    assign_scaffold_folds,
    attach_generation_manifest_audit,
    canonical_descriptors,
    equal_weight_mean,
    exact_hit_curve,
    exact_no_hit_probability,
    mixture_hit_curve,
)


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_cohort_selects_exactly_one_row_per_unique_ligand() -> None:
    manifest = pd.read_csv(ROOT / "data/mapping/casf16_ref_dedup_selection_v1.csv")
    selected = manifest[manifest["selected"].astype(str).str.lower().eq("true")]

    assert len(manifest) == 1236
    assert len(selected) == 1044
    assert selected["ligand_id"].nunique() == 1044
    assert selected["casf_heavy_isomeric_smiles"].nunique() == 1044
    assert selected.groupby("casf_heavy_isomeric_smiles").size().eq(1).all()


def test_exact_probability_matches_direct_combinations() -> None:
    population = 17
    hits = np.asarray([0, 1, 4, 17])
    draws = 6
    observed = 1.0 - exact_no_hit_probability(population, hits, draws)
    expected = np.asarray(
        [
            1.0 - math.comb(population - int(hit), draws) / math.comb(population, draws)
            if population - int(hit) >= draws
            else 1.0
            for hit in hits
        ]
    )

    np.testing.assert_allclose(observed, expected, atol=1e-14)


def test_invalid_candidate_slots_remain_in_probability_denominator() -> None:
    # One valid hit and two valid misses in a ten-slot cache means seven failed slots
    # remain non-hits. Sampling five slots therefore has probability 5/10, not 1.
    probability = float(1.0 - exact_no_hit_probability(10, 1, 5))
    assert math.isclose(probability, 0.5, abs_tol=1e-14)


def test_mixture_probability_multiplies_independent_source_misses() -> None:
    qwen = exact_hit_curve(10, np.asarray([2]), 10)
    loqi = exact_hit_curve(10, np.asarray([3]), 10)
    mixture = mixture_hit_curve(qwen, loqi, 0.5)
    qwen_draws, loqi_draws = allocation_variants(6, 0.5)[0]
    expected = 1.0 - (1.0 - qwen[0, qwen_draws]) * (1.0 - loqi[0, loqi_draws])

    assert qwen_draws == loqi_draws == 3
    np.testing.assert_allclose(mixture[0, 6], expected, atol=1e-14)


def test_equal_ligand_weighting_does_not_weight_by_query_count() -> None:
    frame = pd.DataFrame(
        {
            "ligand": ["many", "many", "many", "few"],
            "coverage": [1.0, 1.0, 1.0, 0.0],
        }
    )
    assert equal_weight_mean(frame, "coverage", "ligand") == 0.5
    assert frame["coverage"].mean() == 0.75


def test_descriptor_and_scaffold_folds_are_deterministic() -> None:
    selected = pd.DataFrame(
        {
            "ligand_id": ["a", "b", "c", "d"],
            "casf_heavy_isomeric_smiles": ["CCO", "CCCO", "c1ccccc1", "c1ccncc1"],
        }
    )
    first = canonical_descriptors(selected)
    second = canonical_descriptors(selected)
    pd.testing.assert_frame_equal(first, second)

    folds_a = assign_scaffold_folds(first, folds=2, seed=19)
    folds_b = assign_scaffold_folds(first, folds=2, seed=19)
    pd.testing.assert_frame_equal(folds_a, folds_b)


def test_policy_budget_is_monotonic_and_high_interval_keeps_ceiling() -> None:
    policy = Policy(3, 3, 7, 100, 500, 1000)
    budgets = policy.budgets(np.arange(12))
    assert np.all(np.diff(budgets) >= 0)
    assert budgets[8:].tolist() == [1000, 1000, 1000, 1000]


def test_generation_manifest_audit_selects_the_configured_source(tmp_path: Path) -> None:
    root = tmp_path / "manifests"
    root.mkdir()
    pd.DataFrame(
        {
            "generation_method": ["other", "wanted"],
            "status": ["ok", "ok"],
            "num_target_confs": [10, 1000],
            "generated_candidates": [8, 997],
            "generation_batches": [1, 3],
            "pb_input_confs": [8, 990],
            "pb_pass_confs": [7, 980],
        }
    ).to_csv(root / "ligand.tsv", sep="\t", index=False)
    audit = pd.DataFrame({"ligand_id": ["ligand", "missing"]})

    result = attach_generation_manifest_audit(
        audit,
        manifest_roots={"qwen": root},
        sources={"qwen": "wanted"},
    )

    assert bool(result.loc[0, "qwen_generation_manifest_available"])
    assert result.loc[0, "qwen_generated_candidates"] == 997
    assert result.loc[0, "qwen_pb_pass_confs"] == 980
    assert not bool(result.loc[1, "qwen_generation_manifest_available"])
    assert result.loc[1, "qwen_generation_status"] == "missing_manifest"
