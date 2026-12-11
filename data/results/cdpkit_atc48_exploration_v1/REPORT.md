# ATC48 four-family CDPKit pharmacophore allocation study

This is an independent ATC48 extension of the PLINDER22 allocation protocol. Candidate budgets, sampling, feature grids, tolerances, CDPKit settings, and validity gates are unchanged. ATC48 lacks PLINDER pocket-cluster labels, so shared folds use exact ligand identity plus exact UniProt target; construction and evaluation PDB structures remain disjoint.

The run contains 65,589 queries across 48 ligands. Coverage is the probability that a fixed candidate library contains at least one PoseBusters- and identity-valid match.

## Experiment in simple terms

- **Individual ligand:** features are taken from one observed ligand pose.
- **Individual interaction:** ligand features are retained when they participate in contacts with the protein.
- **Shared ligand:** features must recur across multiple structures of the same ligand and exact UniProt target; a different PDB structure is held out for evaluation.
- **Shared protein:** the recurring features are defined after protein alignment and the held-out PDB structure is again used only for evaluation. This is the protein-informed secondary family.

Each generated conformer is screened as a fixed geometry. CDPKit may translate and rotate the whole conformer to align it to a query, but it does not rotate internal bonds during matching. A failed validity gate still uses its candidate slot; no replacement candidate is drawn.

| Query family | Queries | Ligands | Parent hypotheses |
| --- | --- | --- | --- |
| Individual Ligand | 22,392 | 48 | 278 |
| Shared Ligand | 17,373 | 28 | 227 |
| Individual Interaction | 16,971 | 46 | 257 |
| Shared Protein | 8,853 | 26 | 168 |

![Examples of the four query families](figures/query_family_examples.png)

## Primary endpoint: coverage at budget 1,000, 4/4 features, 0.5 Å (%)

| Recipe | Individual ligand | Shared ligand | Individual interaction | Shared protein |
| --- | --- | --- | --- | --- |
| Qwen | 97.8 | 98.4 | 97.84 | 99.13 |
| LoQI | 93.59 | 97.41 | 94.77 | 98.55 |
| Qwen/LoQI 90:10 | 97.97 | 98.57 | 98.12 | 99.25 |
| Qwen/LoQI 75:25 | 97.98 | 98.62 | 98.21 | 99.3 |
| Qwen/LoQI 50:50 | 97.79 | 98.52 | 98.08 | 99.2 |
| Qwen/LoQI 25:75 | 97.25 | 98.24 | 97.63 | 98.95 |
| RDKit raw | 91.42 | 93.95 | 92.83 | 95.0 |
| RDKit minimized | 92.21 | 96.79 | 94.46 | 97.54 |

The 90:10 arm tests whether a small LoQI contribution changes coverage while preserving a mostly Qwen library. The Qwen-heavy rows are close, so their mean ordering should be treated as a sensitivity result, not evidence for a uniquely optimal allocation.

![Coverage across all candidate budgets](figures/coverage_budget.png)

## Harder ligand-only tasks at budget 1,000 and 0.5 Å (%)

| Recipe | Individual ligand 5/5 | Individual ligand 6/6 | Shared ligand 5/5 | Shared ligand 6/6 |
| --- | --- | --- | --- | --- |
| Qwen | 87.68 | 78.88 | 89.2 | 80.69 |
| LoQI | 82.35 | 71.63 | 89.33 | 80.69 |
| Qwen/LoQI 90:10 | 88.82 | 80.1 | 90.15 | 81.4 |
| Qwen/LoQI 75:25 | 89.32 | 80.48 | 90.71 | 81.77 |
| Qwen/LoQI 50:50 | 89.22 | 80.33 | 90.97 | 82.05 |
| Qwen/LoQI 25:75 | 88.31 | 79.42 | 90.9 | 82.23 |
| RDKit raw | 68.32 | 53.1 | 72.27 | 58.81 |
| RDKit minimized | 75.68 | 64.8 | 85.6 | 74.03 |

The harder cells show the unaggregated allocation differences. Their ordering can change between the individual- and shared-ligand tasks, so no single allocation should be selected from one cell alone.

![Generator differences across every feature-count and tolerance setting](figures/generator_separation_heatmap.png)

![50:50 sensitivity across feature requirements and tolerances](figures/query_tolerance_heatmap.png)

## Diversity at budget 1,000 and 0.5 Å clustering

| Recipe | Mean clusters | Effective clusters | Valid yield (%) |
| --- | --- | --- | --- |
| Qwen | 286.0 | 229.4 | 88.7 |
| LoQI | 102.6 | 63.5 | 91.0 |
| Qwen/LoQI 90:10 | 280.0 | 218.3 | 88.9 |
| Qwen/LoQI 75:25 | 262.7 | 187.1 | 89.3 |
| Qwen/LoQI 50:50 | 224.1 | 134.6 | 89.9 |
| Qwen/LoQI 25:75 | 174.4 | 93.6 | 90.4 |
| RDKit raw | 223.8 | 182.3 | 99.9 |
| RDKit minimized | 165.6 | 130.0 | 99.9 |

Pure Qwen has the greatest geometric breadth among these recipes. The 90:10 row shows how much of that breadth is retained when one tenth of the fixed candidate budget is assigned to LoQI.

![Diversity across candidate budgets](figures/diversity_budget.png)

![Coverage and diversity shown without imposing a combined score](figures/coverage_diversity_tradeoff.png)

## Simple generation-time estimate

Generation time was not measured in this cached-conformer experiment. The table uses one explicit assumption: one Qwen candidate costs one relative time unit and one LoQI candidate costs two. Batching, GPU memory, and parallel execution can change the real wall time.

| Recipe | Time vs 50:50 (%) | Candidates in same time vs 50:50 (%) |
| --- | --- | --- |
| Qwen | 66.7 | 150.0 |
| Qwen/LoQI 90:10 | 73.3 | 136.4 |
| Qwen/LoQI 75:25 | 83.3 | 120.0 |
| Qwen/LoQI 50:50 | 100.0 | 100.0 |
| Qwen/LoQI 25:75 | 116.7 | 85.7 |
| LoQI | 133.3 | 75.0 |

![Estimated generation time under the twofold-speed assumption](figures/runtime_estimate.png)

Under this assumption, a 90:10 library costs 26.7% less time than 50:50, or produces 36.4% more candidates in the same time. This is an operational estimate, not pharmacophore evidence.

## Interpretation

The 90:10 arm moves diversity and estimated generation cost toward pure Qwen while retaining a small LoQI contribution. It is a useful sensitivity check, not a confirmed optimum: the coverage differences among the Qwen-heavy choices remain small. Pure Qwen remains the diversity maximum among these recipes, while the RDKit baselines generally provide lower pharmacophore coverage.

The complete, non-cherry-picked grid is in `tables/coverage_summary.csv`; molecule-paired differences are in `tables/paired_recipe_differences.csv`; query definitions and exclusions remain under `queries/`.
