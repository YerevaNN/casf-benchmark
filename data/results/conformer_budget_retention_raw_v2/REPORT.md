# Conformer-budget retention by rotatable-bond count

## Question

For each strict rotatable-bond bin, how many candidates are needed to retain a chosen fraction of the ligands recovered when all 1,000 candidates from that source are used?

This is a descriptive analysis on the frozen 1,044-ligand CASF cohort. It does not select a final rule, combine generators, force budgets to increase, round candidate budgets, pool the high-rotatable-bond tail, or choose an RMSD threshold. Every observed exact strict rotatable-bond count is reported first.

## What is counted

A ligand is recovered when at least one valid candidate is within the specified RMSD threshold of its selected CASF crystal pose. Invalid and missing candidates remain non-hit slots. For a budget `K`, recovery is the expected number of ligands recovered by a random `K`-candidate subset of each 1,000-slot source pool. The exact finite-pool expectation is used, so repeated random simulations are unnecessary.

For ligand `i`, let `h_i` be the number of its 1,000 candidate slots that pass the RMSD threshold. Its probability of recovery after selecting `K` candidates without replacement is:

```text
P_i(recovered at K) = 1 - choose(1,000 - h_i, K) / choose(1,000, K)
```

The expected number recovered in a bin is the sum of this probability over the ligands in that bin. **`recovered_at_1000` is the exact number of ligands in that row that have at least one hit among that generator's 1,000 candidates.** It is not a conformer count, a percentage, or a combination of generators. The per-ligand `h_i` values used in this calculation are in `tables/candidate_pool_audit.csv`; they are not averaged across Qwen and LoQI.

Retention is calculated relative to the same bin's recovery with all 1,000 candidates:

```text
retention(K) = expected ligands recovered at K / ligands recovered at 1,000
```

Absolute full-pool recovery is always reported beside retention because retaining 90% of a weak baseline is not strong absolute performance.

Qwen (`qwen_1p7b_fsq_bigdata_step47023_fixed`) and LoQI (`loqi_raw_fixed`) are evaluated separately. Every reported candidate count is the computed integer minimum for that generator; no cross-generator maximum or average is used. `K90`, `K95`, and `K99` are the smallest candidate counts retaining 90%, 95%, and 99% of that row's `recovered_at_1000` count. An empty K value means the generator recovered zero ligands at 1,000, so retention is undefined.

The three RMSD definitions—0.50, 0.75, and 1.00 Å—are shown independently. None is designated primary.

## Exact results — Qwen (`qwen_1p7b_fsq_bigdata_step47023_fixed`)

### RMSD ≤ 0.50 Å

| rb_bin | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0 | 55 | 52 | 1 | 1 | 2 |
| 1 | 111 | 106 | 7 | 13 | 52 |
| 2 | 177 | 171 | 26 | 50 | 216 |
| 3 | 180 | 168 | 125 | 228 | 584 |
| 4 | 148 | 128 | 393 | 601 | 900 |
| 5 | 131 | 94 | 525 | 706 | 927 |
| 6 | 101 | 57 | 653 | 800 | 955 |
| 7 | 54 | 17 | 804 | 898 | 979 |
| 8 | 41 | 9 | 744 | 861 | 971 |
| 9 | 16 | 1 | 900 | 950 | 990 |
| 10 | 11 | 1 | 900 | 950 | 990 |
| 11 | 8 | 0 |  |  |  |
| 12 | 5 | 1 | 900 | 950 | 990 |
| 13 | 4 | 0 |  |  |  |
| 14 | 1 | 0 |  |  |  |
| 17 | 1 | 0 |  |  |  |

### RMSD ≤ 0.75 Å

| rb_bin | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0 | 55 | 52 | 1 | 1 | 1 |
| 1 | 111 | 106 | 4 | 6 | 17 |
| 2 | 177 | 172 | 9 | 17 | 192 |
| 3 | 180 | 177 | 40 | 91 | 554 |
| 4 | 148 | 141 | 116 | 240 | 645 |
| 5 | 131 | 122 | 287 | 518 | 874 |
| 6 | 101 | 94 | 425 | 638 | 912 |
| 7 | 54 | 38 | 377 | 600 | 908 |
| 8 | 41 | 30 | 722 | 849 | 968 |
| 9 | 16 | 7 | 795 | 892 | 978 |
| 10 | 11 | 4 | 746 | 849 | 963 |
| 11 | 8 | 1 | 438 | 527 | 683 |
| 12 | 5 | 3 | 701 | 851 | 970 |
| 13 | 4 | 0 |  |  |  |
| 14 | 1 | 0 |  |  |  |
| 17 | 1 | 0 |  |  |  |

### RMSD ≤ 1.00 Å

| rb_bin | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0 | 55 | 52 | 1 | 1 | 1 |
| 1 | 111 | 107 | 2 | 4 | 19 |
| 2 | 177 | 172 | 5 | 8 | 115 |
| 3 | 180 | 179 | 15 | 34 | 200 |
| 4 | 148 | 145 | 37 | 91 | 431 |
| 5 | 131 | 130 | 112 | 261 | 660 |
| 6 | 101 | 100 | 124 | 214 | 513 |
| 7 | 54 | 48 | 179 | 336 | 716 |
| 8 | 41 | 37 | 428 | 655 | 927 |
| 9 | 16 | 12 | 650 | 813 | 961 |
| 10 | 11 | 10 | 626 | 784 | 952 |
| 11 | 8 | 3 | 701 | 850 | 970 |
| 12 | 5 | 4 | 375 | 553 | 800 |
| 13 | 4 | 0 |  |  |  |
| 14 | 1 | 0 |  |  |  |
| 17 | 1 | 0 |  |  |  |

## Exact results — LoQI (`loqi_raw_fixed`)

### RMSD ≤ 0.50 Å

| rb_bin | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0 | 55 | 52 | 1 | 1 | 3 |
| 1 | 111 | 106 | 7 | 15 | 193 |
| 2 | 177 | 168 | 40 | 100 | 524 |
| 3 | 180 | 153 | 120 | 249 | 626 |
| 4 | 148 | 115 | 313 | 531 | 871 |
| 5 | 131 | 80 | 353 | 567 | 880 |
| 6 | 101 | 58 | 612 | 791 | 956 |
| 7 | 54 | 21 | 740 | 862 | 971 |
| 8 | 41 | 12 | 748 | 864 | 971 |
| 9 | 16 | 3 | 473 | 568 | 730 |
| 10 | 11 | 1 | 900 | 950 | 990 |
| 11 | 8 | 0 |  |  |  |
| 12 | 5 | 1 | 900 | 950 | 990 |
| 13 | 4 | 0 |  |  |  |
| 14 | 1 | 0 |  |  |  |
| 17 | 1 | 0 |  |  |  |

### RMSD ≤ 0.75 Å

| rb_bin | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0 | 55 | 52 | 1 | 1 | 1 |
| 1 | 111 | 106 | 3 | 6 | 24 |
| 2 | 177 | 172 | 17 | 43 | 264 |
| 3 | 180 | 165 | 37 | 110 | 503 |
| 4 | 148 | 133 | 120 | 348 | 853 |
| 5 | 131 | 103 | 228 | 474 | 838 |
| 6 | 101 | 82 | 456 | 666 | 921 |
| 7 | 54 | 36 | 545 | 751 | 949 |
| 8 | 41 | 24 | 495 | 689 | 925 |
| 9 | 16 | 5 | 507 | 751 | 951 |
| 10 | 11 | 3 | 626 | 731 | 878 |
| 11 | 8 | 1 | 225 | 282 | 399 |
| 12 | 5 | 3 | 273 | 381 | 584 |
| 13 | 4 | 0 |  |  |  |
| 14 | 1 | 1 | 369 | 450 | 601 |
| 17 | 1 | 0 |  |  |  |

### RMSD ≤ 1.00 Å

| rb_bin | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0 | 55 | 52 | 1 | 1 | 1 |
| 1 | 111 | 106 | 2 | 4 | 10 |
| 2 | 177 | 172 | 6 | 16 | 112 |
| 3 | 180 | 171 | 16 | 54 | 482 |
| 4 | 148 | 141 | 45 | 136 | 613 |
| 5 | 131 | 117 | 221 | 430 | 794 |
| 6 | 101 | 92 | 123 | 238 | 585 |
| 7 | 54 | 44 | 341 | 588 | 897 |
| 8 | 41 | 29 | 260 | 477 | 859 |
| 9 | 16 | 9 | 776 | 888 | 978 |
| 10 | 11 | 5 | 185 | 252 | 393 |
| 11 | 8 | 3 | 701 | 850 | 970 |
| 12 | 5 | 4 | 264 | 415 | 658 |
| 13 | 4 | 1 | 684 | 777 | 900 |
| 14 | 1 | 1 | 114 | 145 | 214 |
| 17 | 1 | 0 |  |  |  |


## Exploratory range summaries — not selected

The ranges 0–3, 4–6, 7–9, and 10+ were **not inferred from these data**. They came from the user-proposed illustrative grouping, converted to non-overlapping integer ranges so that no ligand is counted twice. They are retained only as a secondary view for evaluating whether such grouping is sensible. They are not a recommendation or final policy.

Each range calculation pools all ligands in that range and finds the range-level K directly. It is not an average of the exact-bin K values.

### Qwen (`qwen_1p7b_fsq_bigdata_step47023_fixed`)

#### RMSD ≤ 0.50 Å

| band | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 497 | 46 | 101 | 379 |
| 4-6 | 380 | 279 | 512 | 700 | 927 |
| 7-9 | 111 | 27 | 794 | 892 | 978 |
| 10+ | 30 | 2 | 900 | 950 | 990 |

#### RMSD ≤ 0.75 Å

| band | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 507 | 15 | 33 | 293 |
| 4-6 | 380 | 357 | 261 | 474 | 849 |
| 7-9 | 111 | 75 | 624 | 792 | 955 |
| 10+ | 30 | 8 | 705 | 832 | 962 |

#### RMSD ≤ 1.00 Å

| band | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 510 | 6 | 14 | 133 |
| 4-6 | 380 | 375 | 86 | 188 | 555 |
| 7-9 | 111 | 97 | 353 | 574 | 897 |
| 10+ | 30 | 17 | 593 | 764 | 946 |

### LoQI (`loqi_raw_fixed`)

#### RMSD ≤ 0.50 Å

| band | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 479 | 44 | 122 | 491 |
| 4-6 | 380 | 253 | 408 | 632 | 911 |
| 7-9 | 111 | 36 | 725 | 851 | 968 |
| 10+ | 30 | 2 | 900 | 950 | 990 |

#### RMSD ≤ 0.75 Å

| band | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 495 | 14 | 42 | 301 |
| 4-6 | 380 | 318 | 262 | 517 | 876 |
| 7-9 | 111 | 65 | 523 | 729 | 942 |
| 10+ | 30 | 8 | 461 | 592 | 804 |

#### RMSD ≤ 1.00 Å

| band | ligands | recovered_at_1000 | K90 | K95 | K99 |
| --- | --- | --- | --- | --- | --- |
| 0-3 | 523 | 501 | 6 | 17 | 168 |
| 4-6 | 380 | 350 | 113 | 277 | 703 |
| 7-9 | 111 | 82 | 398 | 643 | 920 |
| 10+ | 30 | 14 | 357 | 570 | 877 |


## Interpretation

- No final budget rule is selected here. The tables show the raw source-specific inputs needed to choose one.
- Exact RB counts are the primary evidence. Any range should be chosen only after inspecting their behavior and sample sizes.
- The exploratory range tables pool ligands within each range; they do not average exact-bin budgets.
- High-flexibility bins have fewer ligands and much lower absolute full-pool recovery, so their estimated minimum counts are less stable.
- The calculation describes a uniformly random `K`-candidate subset of the 1,000-candidate cache. It does not establish that the first `K` candidates generated have the same behavior. Generation-order quality must be analyzed separately if the intended procedure keeps the first `K`.
- CASF supplies one selected crystal pose per ligand. This measures single-reference recovery, not complete conformational coverage.

## Reproduction

Run `python -m casf_benchmark.cli.analyze_conformer_budget_retention --config src/casf_benchmark/config/conformer_budget_retention.yaml`. Machine-readable exact-bin curves, checkpoint tables, band summaries, figures, the frozen configuration, and input/output hashes are stored beside this report.
