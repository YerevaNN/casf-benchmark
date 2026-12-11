# Conformer-budget retention by rotatable-bond count

## Question

For each strict rotatable-bond bin, how many candidates are needed to retain a chosen fraction of the ligands recovered when all 1,000 candidates from that source are used?

This is a descriptive rule-of-thumb analysis on the frozen 1,044-ligand CASF cohort. It does not impose a fixed number of budget levels. Exact rotatable-bond bins are analyzed first; the four display bands (0–3, 4–6, 7–9, and 10+) are only an operational summary.

## Recovery definition

A ligand is recovered when at least one valid candidate is within the specified RMSD threshold of its selected CASF crystal pose. Invalid and missing candidates remain non-hit slots. For a budget `K`, recovery is the expected number of ligands recovered by a random `K`-candidate subset of each 1,000-slot source pool. The exact finite-pool expectation is used, so repeated random simulations are unnecessary.

Retention is calculated relative to the same bin's recovery with all 1,000 candidates:

```text
retention(K) = expected ligands recovered at K / ligands recovered at 1,000
```

Absolute full-pool recovery is always reported beside retention because retaining 90% of a weak baseline is not strong absolute performance.

Qwen and LoQI are evaluated separately. Budgets in this report are candidates **per ligand and per source**, not a Qwen/LoQI mixture total.

## Primary descriptive result: 0.75 Å and 90% retention

| band | ligands | qwen_exact_bin_guardrail | loqi_exact_bin_guardrail | operational_budget | qwen_recovered_selected | qwen_recovered_1000 | qwen_retention | loqi_recovered_selected | loqi_recovered_1000 | loqi_retention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 40 | 37 | 50 | 489.2 | 507 | 0.965 | 473.3 | 495 | 0.956 |
| 4-6 | 380 | 425 | 456 | 500 | 340.6 | 357 | 0.954 | 301.3 | 318 | 0.948 |
| 7-9 | 111 | 795 | 545 | 800 | 71.4 | 75 | 0.952 | 62.7 | 65 | 0.964 |
| 10+ | 30 | 705 | 461 | 800 | 7.5 | 8 | 0.939 | 7.9 | 8 | 0.990 |

The operational budget is constructed transparently: within each display band, take the largest exact-bin requirement, then the larger requirement of Qwen and LoQI, enforce nondecreasing budgets with flexibility, and round upward to the nearest 50. Consequently, an easy high-population sub-bin cannot hide a harder sub-bin in the same range.

If adjacent bands receive the same operational budget, the data do not support treating them as distinct budget tiers. They remain separate in the table so that this conclusion is visible rather than imposed.

This primary summary uses a mean of 315.1 candidates per ligand and source, 68.5% fewer than 1,000. After conservative source matching and rounding, overall retention is 96.0% for Qwen and 95.4% for LoQI.

The choice of “almost all” materially changes the rule:

| band | budget_for_90pct | budget_for_95pct | budget_for_99pct |
| --- | --- | --- | --- |
| 0-3 | 50 | 150 | 600 |
| 4-6 | 500 | 700 | 950 |
| 7-9 | 800 | 900 | 1000 |
| 10+ | 800 | 900 | 1000 |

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

| band | budget_at_0.5A | budget_at_0.75A | budget_at_1A |
| --- | --- | --- | --- |
| 0-3 | 150 | 50 | 50 |
| 4-6 | 700 | 500 | 250 |
| 7-9 | 900 | 800 | 800 |
| 10+ | 900 | 800 | 800 |

The RMSD threshold is a scientific choice, not a tuning parameter. A 0.5 Å definition requires substantially more candidates than 0.75 Å; 1.0 Å requires fewer. These thresholds should be reported separately rather than averaged.

## Interpretation

- The exact-bin table is the primary evidence. The banded rule is a readable compression of that table.
- The 0–3, 4–6, 7–9, and 10+ ranges are not assumed to require different budgets. Equal fitted budgets are allowed.
- High-flexibility bins have fewer ligands and much lower absolute full-pool recovery, so their exact budget estimates are less stable and should be rounded conservatively.
- The calculation assumes the first `K` generated candidates behave like an exchangeable random subset of the 1,000-candidate cache. If generation order has systematic quality drift, that assumption must be tested separately.
- CASF supplies one selected crystal pose per ligand. This measures single-reference recovery, not complete conformational coverage.

## Reproduction

Run `python -m casf_benchmark.cli.analyze_conformer_budget_retention --config src/casf_benchmark/config/conformer_budget_retention.yaml`. Machine-readable exact-bin curves, checkpoint tables, band summaries, figures, the frozen configuration, and input/output hashes are stored beside this report.
