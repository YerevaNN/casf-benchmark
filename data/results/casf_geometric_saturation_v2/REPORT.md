# CASF geometric-novelty saturation proxy, v2

> **Superseded production mixture.** This file records the earlier 75:25
> Qwen–LoQI analysis. The current 90:10 source-separated analysis and production
> recommendation are in
> [`INTERNAL_MEETING_REPORT.md`](INTERNAL_MEETING_REPORT.md). Do not use the
> 75:25 tiers below as the current recommendation.

## Question

How many conformers should be attempted for a ligand before another batch is
mostly geometrically redundant?

This is an observed-pool proxy. It measures novelty within the existing Qwen and
LoQI generation pools; it does not claim that all physically possible
conformational space has been covered.

## What was calculated

- Cohort: all 1,044 selected, structure-deduplicated CASF reference ligands.
- Generator mixture: 75% Qwen 1.7B FSQ step 47023 and 25% LoQI.
- Geometric state: a passing conformer was new when its symmetry-aware
  heavy-atom RMSD was at least 0.50, 0.75, or 1.00 Å from every earlier greedy
  cluster representative.
- Attempted budgets: 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175,
  200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, and 1,000.
- At each budget `K`, the calculation counted the new geometric states found in
  attempts `K + 1` through `K + 100`.
- Rotatable bonds were recalculated independently for every ligand with RDKit's
  strict definition. Exact bond counts were analyzed first; ranges were formed
  only after inspecting those results.

The primary stopping rule in this report is deliberately concrete: the 75th
percentile across ligands must be at most 5 new states in the next 100 attempts.
In plain language, at least three quarters of the ligands obtain no more than 5
new states from another 100 generation attempts. The rule must hold at the
reported budget and at every larger tested budget, so one unusually quiet block
is not treated as saturation. Budgets are reported exactly as tested, with no
interpolation or rounding. `>1,000` means that the rule was not reached within
the available data.

## Exact rotatable-bond results

### Primary rule: 75th percentile at most 5 new states per next 100 attempts

| Strict rotatable bonds | Ligands | 0.50 Å | 0.75 Å | 1.00 Å |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 55 | 10 | 10 | 10 |
| 1 | 111 | 10 | 10 | 10 |
| 2 | 177 | 125 | 10 | 10 |
| 3 | 180 | >1,000 | 150 | 20 |
| 4 | 148 | >1,000 | 800 | 175 |
| 5 | 131 | >1,000 | >1,000 | 500 |
| 6 | 101 | >1,000 | >1,000 | 700 |
| 7 | 54 | >1,000 | >1,000 | >1,000 |
| 8 | 41 | >1,000 | >1,000 | >1,000 |
| 9 | 16 | >1,000 | >1,000 | >1,000 |
| 10 | 11 | >1,000 | >1,000 | >1,000 |
| 11 | 8 | >1,000 | >1,000 | >1,000 |
| 12 | 5 | >1,000 | >1,000 | >1,000 |
| 13 | 4 | >1,000 | >1,000 | >1,000 |
| 14 | 1 | >1,000 | >1,000 | >1,000 |
| 17 | 1 | >1,000 | >1,000 | >1,000 |

The smallest tested budget was 10. Therefore a value of 10 means "10 was
already sufficient under this test," not that 10 is the mathematically exact
minimum.

### Less conservative sensitivity: median at most 5 new states

| Strict rotatable bonds | Ligands | 0.50 Å | 0.75 Å | 1.00 Å |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 55 | 10 | 10 | 10 |
| 1 | 111 | 10 | 10 | 10 |
| 2 | 177 | 10 | 10 | 10 |
| 3 | 180 | 250 | 20 | 10 |
| 4 | 148 | >1,000 | 250 | 30 |
| 5 | 131 | >1,000 | 600 | 100 |
| 6 | 101 | >1,000 | >1,000 | 350 |
| 7 | 54 | >1,000 | >1,000 | 500 |
| 8 | 41 | >1,000 | >1,000 | >1,000 |
| 9 | 16 | >1,000 | >1,000 | >1,000 |
| 10 | 11 | >1,000 | >1,000 | >1,000 |
| 11 | 8 | >1,000 | >1,000 | >1,000 |
| 12 | 5 | >1,000 | >1,000 | >1,000 |
| 13 | 4 | >1,000 | >1,000 | >1,000 |
| 14 | 1 | >1,000 | >1,000 | >1,000 |
| 17 | 1 | >1,000 | >1,000 | >1,000 |

The complete machine-readable rule table also contains cutoffs of 1, 5, and 10
new states for both the median and the 75th percentile. The two tables above are
not the only calculated results.

## Data-derived merged ranges

Ranges were not fixed before the calculation. Each merged range uses the larger
exact-count budget needed by its members. A tail marked as a cap groups cases
where 1,000 did not establish saturation; it does not claim that every member of
the tail has identical behavior.

### 1.00 Å: aggressive, coarse geometric resolution

| Strict rotatable bonds | Ligands | Budget | Median new states in next 100 | 75th percentile | Ligands with at most 5 new states | Meaning |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0–3 | 523 | 20 | 0 | 2 | 481/523 | stopping rule met |
| 4 | 148 | 175 | 2 | 5 | 114/148 | stopping rule met |
| 5–6 | 232 | 700 | 2 | 5 | 182/232 | stopping rule met |
| 7+ | 141 | 1,000 | 9 | 25 | 59/141 | cap; not saturated |

This rule uses 339,760 attempts rather than 1,044,000, a reduction of 704,240
attempts (67.455938697318%).

### 0.75 Å: middle resolution

| Strict rotatable bonds | Ligands | Budget | Median new states in next 100 | 75th percentile | Ligands with at most 5 new states | Meaning |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0–2 | 343 | 10 | 1 | 2 | 299/343 | stopping rule met |
| 3 | 180 | 150 | 1.5 | 5 | 143/180 | stopping rule met |
| 4 | 148 | 800 | 2 | 5 | 114/148 | stopping rule met |
| 5+ | 373 | 1,000 | 12 | 27 | 118/373 | cap; not saturated |

This rule uses 521,830 attempts, a reduction of 522,170 attempts
(50.01628352490422%).

### 0.50 Å: strict, fine geometric resolution

| Strict rotatable bonds | Ligands | Budget | Median new states in next 100 | 75th percentile | Ligands with at most 5 new states | Meaning |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0–1 | 166 | 10 | 1 | 2 | 148/166 | stopping rule met |
| 2 | 177 | 125 | 1 | 4 | 140/177 | stopping rule met |
| 3+ | 701 | 1,000 | 17 | 42 | 205/701 | cap; not saturated |

This rule uses 724,785 attempts, a reduction of 319,215 attempts
(30.576149425287355%).

## Interpretation

The thresholds answer different questions. At 1.00 Å, two conformers are
treated as the same state even when finer changes remain, so saturation appears
early. At 0.50 Å, much smaller changes count as new states, and flexible ligands
continue yielding novelty after 1,000 attempts. The new 0.75 Å analysis is a
useful central heuristic: it reduces generation by about half on this CASF
composition while retaining a stricter notion of geometric difference than the
1.00 Å rule. It does not support reducing the 5+ rotatable-bond tail below the
available 1,000-attempt cap.

## Limits

- Results are conditional on these two generators, the 75:25 allocation, and
  the existing generated pools.
- Greedy clustering depends on stream order. This run used one declared,
  deterministic seed (`20261125`). A manuscript claim should add order
  replicates or bootstrap uncertainty.
- PoseBusters-rejected source records were not retained in the SDFs. They were
  represented as randomly positioned empty attempt slots, so the stopping rule
  measures useful novelty per generation attempt, not only duplicate rate among
  valid conformers.
- Counts above 9 rotatable bonds are sparse: 16 ligands have 9 bonds, 11 have
  10, and fewer than 10 occur at every higher exact count. The tail supports a
  conservative cap, not precise bond-specific budgets.
- This measures generator-accessible geometric novelty, not complete physical
  or thermodynamic conformational space.

No smoothing, fitted curve, forced ordering across bond counts, or rounded
budget was used. Exact per-ligand values, all exact-count summaries, the complete
rule sensitivity table, and the merged rule table are retained under `tables/`.
