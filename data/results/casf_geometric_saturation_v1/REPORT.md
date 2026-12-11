# CASF geometric-novelty saturation proxy

## Question

How many conformers can be attempted for a ligand before an additional batch is
mostly geometrically redundant?

This analysis is an observed-pool proxy. It measures novelty relative to the
existing Qwen and LoQI generation pools and does not claim saturation of all
physically accessible conformational space.

## Calculation

- Cohort: the 1,044 selected, structure-deduplicated CASF reference ligands.
- Source mixture: 75% Qwen 1.7B FSQ step 47023 and 25% LoQI.
- Available pools: 1,000 attempted conformers per source and ligand, after which
  PoseBusters-passing conformers were retained in the source SDFs.
- The retained conformers and the rejected slots were placed in a deterministic
  random order, and the two source streams were interleaved 75:25.
- A conformer was counted as a new geometric state when its symmetry-aware,
  heavy-atom RMSD was at least the stated threshold from every earlier cluster
  representative.
- After budgets of 20, 50, 100, 200, 400, 600, 800, and 1,000 attempted
  conformers, the analysis counted the new states discovered in the next 100
  attempts.
- Rotatable bonds were recalculated from the canonical cohort SMILES with RDKit
  `CalcNumRotatableBonds(strict=True)`.

## Main 1.0 Å result

The ranges below were selected after inspecting the exact rotatable-bond rows.
The boundaries coincide with visible changes in the novelty curves at 3/4, 5/6,
and 7/8 rotatable bonds.

| Strict rotatable bonds | Ligands | Tested budget | Median new states in next 100 | 75th percentile | Ligands with at most 5 new states |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0–3 | 523 | 20 | 0 | 2 | 481/523 |
| 4–5 | 279 | 400 | 1 | 4 | 224/279 |
| 6–7 | 155 | 1,000 | 2 | 5 | 118/155 |
| 8+ | 87 | 1,000 | 16 | 35 | 22/87 |

At a 1.0 Å resolution, the direct rule of thumb supported by this proxy is:

- 0–3 rotatable bonds: 20 conformers; 20 is the smallest tested budget, so the
  actual stopping point may be lower.
- 4–5 rotatable bonds: 400 conformers.
- 6–7 rotatable bonds: 1,000 conformers.
- 8 or more rotatable bonds: 1,000 conformers did not reach the same redundancy
  regime; treat 1,000 as a cap, not as evidence of saturation.

Applied to the CASF cohort composition, this rule uses 364,060 attempted
conformers instead of 1,044,000, a reduction of 680,940 attempts
(65.12835249042146%).

## Resolution sensitivity

At 0.5 Å, the result is much stricter. The 0–3 group reaches a median of 1 and a
75th percentile of 3 new states per next 100 attempts at a budget of 400. The
more flexible groups are not close to the same regime even at 1,000 attempts:

| Strict rotatable bonds | Ligands | Budget | Median new states in next 100 | 75th percentile |
| ---: | ---: | ---: | ---: | ---: |
| 0–3 | 523 | 400 | 1 | 3 |
| 4–5 | 279 | 1,000 | 12 | 25 |
| 6–7 | 155 | 1,000 | 40 | 56.5 |
| 8+ | 87 | 1,000 | 73 | 81 |

Thus, 1.0 Å is the practical threshold for a compact production heuristic,
whereas 0.5 Å shows that fine-grained geometric variation continues to accrue
for flexible ligands.

## Interpretation limits

- The result is conditional on these two generators and the 75:25 allocation.
- Greedy clustering depends on input order. This run uses one declared,
  deterministic seed (`20261125`). A manuscript figure should add several order
  replicates or a bootstrap sensitivity interval.
- The high-flexibility tail is small: only 16 ligands have 9 rotatable bonds, 11
  have 10, and fewer than 10 occur at each higher exact count.
- The source SDFs retain PB-passing conformers rather than the original rejected
  records. Rejected records were therefore inserted as randomly positioned empty
  attempted slots. This has little effect for most ligands because validity is
  high, but it is still an explicit approximation.
- The result measures generator-accessible geometric novelty, not complete
  thermodynamic conformational space.

The complete exact-rotatable-bond and per-ligand values are retained in the
`tables/` directory; no smoothing or forced monotonic adjustment was applied.
