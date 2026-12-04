# Sensitivity of the geometric-saturation rule

## Question

The original 0.75 Å analysis used three choices:

- **5 new states**: after selecting a budget of `K` conformers, the next 100 generation attempts may add at most five geometrically new states for the 75th-percentile ligand.
- **100 attempts**: novelty is measured over the next 100 generation attempts.
- **75th percentile**: the rule is intended to hold for approximately three quarters of the ligands in an exact rotatable-bond group.

The stopping budget is the smallest tested `K` that passes this rule at `K` and at every larger tested budget. This report tests whether the resulting recommendation depends strongly on either number.

## Sensitivity experiment

The experiment uses the same 1,044 selected CASF ligands, 75:25 Qwen–LoQI mixture, 0.75 Å geometric threshold, exact strict rotatable-bond counts, random seed, and tested budgets as the main analysis.

Three look-ahead windows were tested: 50, 100, and 200 attempts. For a fair comparison, the allowable novelty was expressed as a rate: 2.5, 5, or 10 new states per 100 attempts. Thus, the 5% rule allows 2.5 states over 50 attempts, 5 over 100, or 10 over 200. Fractional values are possible because the decision is based on the 75th percentile across ligands.

### What is a new geometric state?

A new state is a generated conformer that is not a geometric duplicate of any state already accepted for the same ligand. The conformers are processed sequentially:

1. The first valid conformer becomes the first state.
2. For every later valid conformer, calculate its symmetry-aware, aligned heavy-atom RMSD to every previously accepted state.
3. If it is less than 0.75 Å from any accepted state, count it as another sample of an existing state.
4. If it is at least 0.75 Å from every accepted state, count it as one new state and add it to the accepted set used for subsequent comparisons.

For example, suppose that after `K` generation attempts a ligand has 73 accepted geometric states. Among the next 100 attempts, five conformers are at least 0.75 Å from all states accepted before them. The next block therefore contributes five new states, and the accepted set grows from 73 to 78. All other valid conformers in that block are geometric repeats at this resolution. Failed or invalid generation attempts remain part of the 100 attempted slots but cannot contribute a state.

This is an operational, order-dependent proxy for geometric coverage, not proof of five physical energy basins or five biologically distinct conformations. The stream order is randomized with a fixed seed so that the calculation is reproducible. Energy and distance to the experimental reference are not used in deciding whether a state is new.

![Full parameter-sensitivity heatmap](figures/parameter_sensitivity_heatmap.png)

Gray cells mean that the stopping condition was not reached by the largest tested budget of 1,000. They should not be interpreted as a demonstrated stopping budget of 1,000.

## What happens when only the window is changed?

Here the allowable novelty rate stays fixed at five new states per 100 attempts.

| Exact rotatable bonds | Ligands | 50-attempt window | 100-attempt window | 200-attempt window |
|---:|---:|---:|---:|---:|
| 0 | 55 | 10 | 10 | 10 |
| 1 | 111 | 10 | 10 | 10 |
| 2 | 177 | 30 | 10 | 10 |
| 3 | 180 | 200 | 150 | 80 |
| 4 | 148 | 900 | 800 | 800 |
| 5 or more | 373 | >1,000 | >1,000 | >1,000 |

The window matters at two and three rotatable bonds, but it does not change the overall structure of the rule. Zero and one bonds stop at 10 under every window, four bonds remain expensive, and five or more do not satisfy the rule by 1,000.

If every `>1,000` result is implemented as a production cap of 1,000, the estimated workload reduction relative to generating 1,000 conformers for every ligand is:

| Window | Workload reduction |
|---:|---:|
| 50 | 47.397510% |
| 100 | 50.016284% |
| 200 | 51.223180% |

The 100-attempt choice is therefore not producing a uniquely favorable result. It lies between the shorter and longer windows.

## What happens when only the allowable novelty is changed?

Here the look-ahead window stays fixed at 100 attempts.

| Exact rotatable bonds | Ligands | Strict: 2.5 new/100 | Middle: 5 new/100 | Permissive: 10 new/100 |
|---:|---:|---:|---:|---:|
| 0 | 55 | 10 | 10 | 10 |
| 1 | 111 | 10 | 10 | 10 |
| 2 | 177 | 40 | 10 | 10 |
| 3 | 180 | 400 | 150 | 40 |
| 4 | 148 | >1,000 | 800 | 400 |
| 5 or more | 373 | >1,000 | >1,000 | >1,000 |

The novelty cutoff is the more consequential choice. It changes the recommendation for three rotatable bonds from 40 to 400 and for four rotatable bonds from 400 to more than 1,000.

With the same 1,000-conformer production cap for unresolved groups:

| Allowable novelty | Workload reduction |
|---:|---:|
| 2.5 new states per 100 | 42.362069% |
| 5 new states per 100 | 50.016284% |
| 10 new states per 100 | 57.583333% |

## What happens when the ligand coverage target is changed?

The percentile is also a policy choice. The table below fixes the geometric threshold at 0.75 Å, the look-ahead window at 100 attempts, and the novelty cutoff at five new states. It changes only the required fraction of ligands that must pass the novelty rule at the selected budget and every larger tested budget.

| Exact rotatable bonds | Ligands | 50% pass | 75% pass | 80% pass | 90% pass | 95% pass |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 55 | 10 | 10 | 10 | 10 | 10 |
| 1 | 111 | 10 | 10 | 10 | 10 | 20 |
| 2 | 177 | 10 | 10 | 10 | 40 | 125 |
| 3 | 180 | 20 | 100 | 175 | 450 | >1,000 |
| 4 | 148 | 250 | 800 | >1,000 | >1,000 | >1,000 |
| 5 | 131 | 600 | >1,000 | >1,000 | >1,000 | >1,000 |
| 6 or more | 242 | >1,000 | >1,000 | >1,000 | >1,000 | >1,000 |

![Ligand-coverage sensitivity and percentile interpolation](figures/coverage_sensitivity_heatmap.png)

The required coverage has a large effect at three and four rotatable bonds. It is therefore incorrect to present 75% as a value uniquely determined by the data. It is a stated operating point: accepting the budget when the rule works for at least three of every four ligands in that complexity group.

There is also a technical reason to state the rule as a **direct fraction of ligands passing**, rather than as an interpolated percentile. At three rotatable bonds and a budget of 100, exactly 135 of 180 ligands, or 75.0%, have at most five new states. However, the interpolated 75th percentile is 5.25, so the percentile calculation rejects 100 and returns 150. The direct coverage statement is simpler and corresponds exactly to the intended claim.

Using a production cap of 1,000 for unresolved groups, direct coverage targets produce these total workload reductions:

| Required fraction passing | Workload reduction |
|---:|---:|
| 50% | 65.073755% |
| 75% | 50.878352% |
| 80% | 46.750000% |
| 90% | 41.500000% |
| 95% | 30.469828% |

## Interpretation and recommendation

The stable conclusions are:

1. **Zero and one rotatable bond:** 10 conformers is supported by every tested parameter combination.
2. **Two rotatable bonds:** 10 conformers is supported by the middle and permissive rules. A stricter 2.5% rule raises this to 20–50 depending on the window.
3. **Three and four rotatable bonds:** the chosen definition of "little remaining novelty" materially affects the budget. These numbers must be presented as a heuristic trade-off, not as a uniquely determined physical constant.
4. **Five or more rotatable bonds:** no tested combination demonstrates saturation by 1,000. A recommendation of 1,000 here is a practical cap, not evidence that the geometric space is exhausted.

For the main paper, retain **five new states over the next 100 attempts** as the central novelty rule, but replace the interpolated-percentile language with the direct statement that **at least 75% of ligands must pass the rule**. This is explicitly a balanced operating choice, not a discovered constant. The corresponding practical tiers are:

| Strict rotatable bonds | Generation budget | Interpretation |
|---:|---:|---|
| 0–2 | 10 | Supported under the central rule; RB 0–1 are fully insensitive in this test |
| 3 | 100 | Exactly 75% pass at 100; the old value of 150 was caused by percentile interpolation |
| 4 | 800 | Central trade-off; sensitivity range is 300 to >1,000 |
| 5+ | 1,000 cap | Saturation was not demonstrated by 1,000 |

The paper should show the sensitivity result alongside the chosen rule. The defensible claim is not that `5`, `100`, or `75%` are uniquely correct. They define a transparent middle operating point. A more conservative 80% requirement would change the three-bond budget to 175 and leave four bonds unresolved by 1,000; a 90% requirement would change the two- and three-bond budgets to 40 and 450. The broad complexity trend is stable, while the precise budgets at three and four rotatable bonds depend on the desired population coverage.

## Files

- `tables/per_ligand_parameter_sensitivity.csv`: one row per ligand, budget, and window.
- `tables/parameter_sensitivity_summary.csv`: group summaries for every exact rotatable-bond count.
- `tables/parameter_sensitivity_rules.csv`: stopping budget for every parameter combination.
- `tables/coverage_sensitivity_rules.csv`: percentile and direct-coverage results from 50% through 95%.
- `tables/coverage_sensitivity_workload.csv`: total workload under each population target.
- `figures/parameter_sensitivity_heatmap.png`: complete visual comparison.
- `figures/coverage_sensitivity_heatmap.png`: direct coverage versus percentile interpolation.
- `metadata.json`: analysis settings and software version.
