# Conformer-budget retention by rotatable-bond count

## Question

For each strict rotatable-bond bin, how many candidates are needed to retain a chosen fraction of the ligands recovered when all 1,000 candidates from that source are used?

This is a descriptive analysis on the frozen 1,044-ligand CASF cohort. It does not select a final rule, combine generators, force budgets to increase, or round any result. Exact rotatable-bond bins and the requested four ranges (0–3, 4–6, 7–9, and 10+) are both reported.

## What is counted

A ligand is recovered when at least one valid candidate is within the specified RMSD threshold of its selected CASF crystal pose. Invalid and missing candidates remain non-hit slots. For a budget `K`, recovery is the expected number of ligands recovered by a random `K`-candidate subset of each 1,000-slot source pool. The exact finite-pool expectation is used, so repeated random simulations are unnecessary.

For ligand `i`, let `h_i` be the number of its 1,000 candidate slots that pass the RMSD threshold. Its probability of recovery after selecting `K` candidates without replacement is:

```text
P_i(recovered at K) = 1 - choose(1,000 - h_i, K) / choose(1,000, K)
```

The expected number recovered in a bin is the sum of this probability over the ligands in that bin. At `K=1,000`, this is simply the exact count of ligands with `h_i > 0`. The per-ligand `h_i` values used in this calculation are in `tables/candidate_pool_audit.csv`; they are not averaged across Qwen and LoQI.

Retention is calculated relative to the same bin's recovery with all 1,000 candidates:

```text
retention(K) = expected ligands recovered at K / ligands recovered at 1,000
```

Absolute full-pool recovery is always reported beside retention because retaining 90% of a weak baseline is not strong absolute performance.

Qwen (`qwen_1p7b_fsq_bigdata_step47023_fixed`) and LoQI (`loqi_raw_fixed`) are evaluated separately. Every reported candidate count is the computed integer minimum for that generator; no cross-generator maximum or average is used.

## Range-pooled requirements at 0.75 Å

| band | source | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- | --- |
| 0-3 | loqi | 523 | 495 | 14 | 42 | 301 |
| 0-3 | qwen | 523 | 507 | 15 | 33 | 293 |
| 4-6 | loqi | 380 | 318 | 262 | 517 | 876 |
| 4-6 | qwen | 380 | 357 | 261 | 474 | 849 |
| 7-9 | loqi | 111 | 65 | 523 | 729 | 942 |
| 7-9 | qwen | 111 | 75 | 624 | 792 | 955 |
| 10+ | loqi | 30 | 8 | 461 | 592 | 804 |
| 10+ | qwen | 30 | 8 | 705 | 832 | 962 |

For example, `K90=261` for Qwen in the 4–6 range means that selecting 261 candidates per ligand recovers, in expectation, at least 90% of the number of 4–6-rotatable-bond ligands recovered with all 1,000 Qwen candidates. This is one calculation pooled over all ligands in that range, not an average of the three exact-bin minima.

The pooled range table can hide variation inside a broad range. The exact-bin table below is therefore the primary diagnostic for deciding whether those ranges are sensible.

## Exact-bin requirements at 0.75 Å

| rb_bin | source | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | loqi | 55 | 52 | 1 | 1 | 1 |
| 0 | qwen | 55 | 52 | 1 | 1 | 1 |
| 1 | loqi | 111 | 106 | 3 | 6 | 24 |
| 1 | qwen | 111 | 106 | 4 | 6 | 17 |
| 2 | loqi | 177 | 172 | 17 | 43 | 264 |
| 2 | qwen | 177 | 172 | 9 | 17 | 192 |
| 3 | loqi | 180 | 165 | 37 | 110 | 503 |
| 3 | qwen | 180 | 177 | 40 | 91 | 554 |
| 4 | loqi | 148 | 133 | 120 | 348 | 853 |
| 4 | qwen | 148 | 141 | 116 | 240 | 645 |
| 5 | loqi | 131 | 103 | 228 | 474 | 838 |
| 5 | qwen | 131 | 122 | 287 | 518 | 874 |
| 6 | loqi | 101 | 82 | 456 | 666 | 921 |
| 6 | qwen | 101 | 94 | 425 | 638 | 912 |
| 7 | loqi | 54 | 36 | 545 | 751 | 949 |
| 7 | qwen | 54 | 38 | 377 | 600 | 908 |
| 8 | loqi | 41 | 24 | 495 | 689 | 925 |
| 8 | qwen | 41 | 30 | 722 | 849 | 968 |
| 9 | loqi | 16 | 5 | 507 | 751 | 951 |
| 9 | qwen | 16 | 7 | 795 | 892 | 978 |
| 10+ | loqi | 30 | 8 | 461 | 592 | 804 |
| 10+ | qwen | 30 | 8 | 705 | 832 | 962 |

`K90`, `K95`, and `K99` are the smallest candidate counts retaining 90%, 95%, and 99% of the bin's recovery at 1,000. The 10+ bin is pooled because individual counts above 9 contain too few ligands for stable separate rules.

## Threshold sensitivity at 90% retention

| threshold_angstrom | band | source | ligands | recovered_at_1000 | pooled_minimum_budget |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0-3 | loqi | 523 | 479 | 44 |
| 0.5 | 0-3 | qwen | 523 | 497 | 46 |
| 0.5 | 4-6 | loqi | 380 | 253 | 408 |
| 0.5 | 4-6 | qwen | 380 | 279 | 512 |
| 0.5 | 7-9 | loqi | 111 | 36 | 725 |
| 0.5 | 7-9 | qwen | 111 | 27 | 794 |
| 0.5 | 10+ | loqi | 30 | 2 | 900 |
| 0.5 | 10+ | qwen | 30 | 2 | 900 |
| 0.75 | 0-3 | loqi | 523 | 495 | 14 |
| 0.75 | 0-3 | qwen | 523 | 507 | 15 |
| 0.75 | 4-6 | loqi | 380 | 318 | 262 |
| 0.75 | 4-6 | qwen | 380 | 357 | 261 |
| 0.75 | 7-9 | loqi | 111 | 65 | 523 |
| 0.75 | 7-9 | qwen | 111 | 75 | 624 |
| 0.75 | 10+ | loqi | 30 | 8 | 461 |
| 0.75 | 10+ | qwen | 30 | 8 | 705 |
| 1.0 | 0-3 | loqi | 523 | 501 | 6 |
| 1.0 | 0-3 | qwen | 523 | 510 | 6 |
| 1.0 | 4-6 | loqi | 380 | 350 | 113 |
| 1.0 | 4-6 | qwen | 380 | 375 | 86 |
| 1.0 | 7-9 | loqi | 111 | 82 | 398 |
| 1.0 | 7-9 | qwen | 111 | 97 | 353 |
| 1.0 | 10+ | loqi | 30 | 14 | 357 |
| 1.0 | 10+ | qwen | 30 | 17 | 593 |

The RMSD threshold is a scientific choice, not a tuning parameter. A 0.5 Å definition requires substantially more candidates than 0.75 Å; 1.0 Å requires fewer. These thresholds should be reported separately rather than averaged.

## Interpretation

- No final budget rule is selected here. The tables show the raw source-specific inputs needed to choose one.
- The range table pools all ligands within each range. It does not average exact-bin budgets. The exact-bin table shows whether one rotatable-bond count behaves differently from the rest of its range.
- High-flexibility bins have fewer ligands and much lower absolute full-pool recovery, so their estimated minimum counts are less stable.
- The calculation assumes the first `K` generated candidates behave like an exchangeable random subset of the 1,000-candidate cache. If generation order has systematic quality drift, that assumption must be tested separately.
- CASF supplies one selected crystal pose per ligand. This measures single-reference recovery, not complete conformational coverage.

## Reproduction

Run `python -m casf_benchmark.cli.analyze_conformer_budget_retention --config src/casf_benchmark/config/conformer_budget_retention.yaml`. Machine-readable exact-bin curves, checkpoint tables, band summaries, figures, the frozen configuration, and input/output hashes are stored beside this report.
