# Four-family exploratory PLINDER22 CDPKit pharmacophore study

## Executive conclusion

No single recipe has the highest mean in all four reference cells; the result is a family-dependent performance profile rather than a universal winner. Every reference-cell lead is below 0.2 percentage points, so these means are near-ties.

| Family | Highest mean | Coverage | Lead over second |
| --- | --- | --- | --- |
| Individual ligand | Q75/L25 | 98.52% | 0.01 pp |
| Individual interaction | Q90/L10 | 98.82% | 0.03 pp |
| Shared ligand | Qwen | 99.78% | 0.03 pp |
| Shared protein | Qwen | 99.40% | 0.03 pp |

The most defensible single default from this experiment is Qwen: it is highest or tied-highest in 2/4 reference cells and has the largest effective diversity. The tradeoff is its 91.2% valid yield versus essentially 100% for the RDKit controls. The fixed mixtures do not establish complementarity beyond choosing the better pure generator molecule by molecule.

The clearest Qwen/LoQI distinction is not a simple winner–loser split. Qwen reaches more distinct pharmacophore hypotheses, while LoQI places more of its conformers inside the hypotheses it does reach. At the reference setting, LoQI's valid-hit fraction is 3.7–8.4 percentage points higher even though its at-least-one-hit coverage is lower. The result is therefore a breadth–density–diversity–validity profile. Qwen-heavy mixtures can improve small-budget aggregate coverage, but they reduce diversity and do not consistently beat the better pure method for each molecule.

## 1. Experimental design

### Scientific question

The experiment asked whether conformers from Qwen, LoQI, fixed Qwen/LoQI mixtures, and two RDKit controls could satisfy pharmacophore constraints derived from experimental PLINDER22 structures. It deliberately separated pose-specific queries from shared hypotheses, and ligand-only features from protein-interaction features. All references, folds, query rules, seeds, and validity rules were selected before full candidate screening; generator results were not used to tune the hypotheses.

No new conformers were generated. Each method contributed its existing 1,000 supplied slots for each of 22 ligand identities. CDPKit 1.3.0 performed feature perception, ligand pharmacophore alignment, database construction, and native Boolean matching.

### Four query families

| Family | Reference information | Alignment | Question |
| --- | --- | --- | --- |
| Individual ligand | One experimental ligand pose | None | Can generated conformers satisfy pose-specific ligand features? |
| Individual interaction | Ligand features selected by one experimental protein complex | None | Can generated conformers satisfy pose-specific interaction features? |
| Shared ligand | Multiple poses of the same ligand | CDPL ligand-feature alignment | Can generated conformers satisfy a ligand-only feature core shared across structures? |
| Shared protein | Multiple complexes of the same ligand | Sequence-resolved pocket Cα alignment; no later feature realignment | Can generated conformers satisfy interaction features shared in a protein-site frame? |

For individual families, up to six experimental poses per molecule were selected across PDB structures and native conformational clusters. Shared families used the same construction/held-out folds: normally two construction PDBs and one held-out PDB, with three-construction-PDB secondary arms where possible. All records from the held-out PDB were excluded from construction.

Shared ligand models retained anchor features supported after CDPL ligand-feature alignment. Shared protein models used a proper rigid pocket Cα alignment and transformed ligand interaction features into that protein frame; they were not feature-realigned afterward. This preserved the intended distinction between ligand- and protein-context alignment.

![Representative geometry-selected queries from the four families](figures/query_family_examples.png)

### Final frozen variables

| Variable block | Final setting |
| --- | --- |
| Panel and pools | 22 ligand identities; Qwen, LoQI, RDKit raw, and RDKit minimized; exactly 1,000 supplied slots per method and molecule |
| Individual references | Up to 6 poses per molecule, selected deterministically across PDBs and native conformational clusters |
| Shared folds | Primary: 2 construction PDBs + 1 held-out PDB; secondary: 3 construction PDBs; up to 3 held-out folds per compatible group |
| Query families | Individual ligand, individual interaction, shared ligand, shared protein |
| Feature requirements | 3/3, 4/4, 5/5, 6/6, 4/5, 5/6, plus the full available hypothesis |
| Position tolerance | 0.5, 0.75, and 1.0 Å; the hypothesis itself is unchanged across tolerances |
| Subset construction | Up to 5 deterministic subsets; seed 20261118; distinct non-collinear centers required |
| Shared support | 2 poses/all support (primary); 3 poses/all support and 3 poses/≥2-of-3 support (secondary) |
| Recipes | Qwen, LoQI, Q90/L10, Q75/L25, Q50/L50, Q25/L75, RDKit raw, RDKit minimized |
| Attempt budgets | 20, 100, 500, and 1,000; uniform without replacement; no validity-based refilling |
| Valid hit | Native CDPL match AND saved PoseBusters pass AND stored-graph identity pass AND coordinate-derived identity pass |
| Diversity | 20 fixed draws per recipe/budget; symmetry-aware heavy-atom RMSD; greedy clusters at 0.5 and 1.0 Å |
| Weighting | Subsets within parent, parents/folds within molecule, then molecules equally |
| Uncertainty | Molecule-level exploratory bootstrap; not adjusted for searching the full grid |

Position-only features were used: directions and exclusion volumes were disabled. A query was constructed once and reused unchanged at all three radii, so tolerance effects do not reflect rebuilt hypotheses. Candidate extra features were allowed. Invalid budget slots were retained as failed attempts rather than removed or replaced.

### Validation and freeze

Before large screening, the protocol passed exact-match, rigid-motion, missing-feature, omitted-feature, radius-boundary, mirror-identity, duplicate-record, one-conformer-per-record, and source-coordinate controls. Four chemistry-selected pilot molecules showed no tolerance-nesting violation. The config, query manifest, database hashes, software version, source hashes, and validity policy were then frozen.

## 2. Realized analysis scope

| Family | Queries | Parents | Molecules with any query | Molecules in reference cell |
| --- | --- | --- | --- | --- |
| Individual ligand | 11,430 | 132 | 22 | 22 |
| Individual interaction | 7,191 | 132 | 22 | 22 |
| Shared ligand | 26,388 | 318 | 20 | 20 |
| Shared protein | 12,450 | 227 | 18 | 14 |

The final grid contains 57,459 unique query contents from 809 parents. Reference preparation used 132 individual poses and 231 shared folds from 364 native ligand/protein pairs. Diversity always used all 22 molecules, independently of shared-query availability.

Recorded construction exclusions were:

- insufficient_distinct_noncollinear_features: 762
- support_rule_not_defined_for_construction_count: 288
- fewer_than_three_shared_features: 85
- ValueError: Ambiguous protein-chain assignment gives different ligand transforms: 6

These are availability exclusions, not generator misses. Coverage was averaged over subset variants within a parent, then parents/folds within a molecule, then molecules equally; a molecule with more references or more admissible subsets could not dominate the result.

## 3. Findings

### 3.1 Coverage depends on candidate budget

At the continuity setting (4/4 features, 0.5 Å), the small K=20 budget gives:

| Family | Qwen | LoQI | Q90/L10 | Q75/L25 | Q50/L50 | Q25/L75 | RDKit raw | RDKit minimized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Individual ligand | 79.06% | 76.73% | 81.07% | 82.07% | 82.26% | 81.30% | 74.45% | 77.74% |
| Individual interaction | 77.64% | 74.33% | 79.28% | 80.15% | 80.26% | 79.28% | 70.41% | 76.55% |
| Shared ligand | 84.74% | 81.96% | 86.63% | 87.52% | 87.54% | 86.56% | 79.14% | 84.57% |
| Shared protein | 78.41% | 74.27% | 79.98% | 80.82% | 80.84% | 79.68% | 69.83% | 73.75% |

The best fixed mixture is 2.43–3.19 percentage points above pure Qwen across the four families at K=20. This is an aggregate efficiency gain, not evidence that a fixed mixture beats the better pure generator for every molecule.

At K=1,000 the same reference setting gives:

| Family | Qwen | LoQI | Q90/L10 | Q75/L25 | Q50/L50 | Q25/L75 | RDKit raw | RDKit minimized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Individual ligand | 98.33% | 94.39% | 98.51% | 98.52% | 98.39% | 98.06% | 90.91% | 89.09% |
| Individual interaction | 98.79% | 94.77% | 98.82% | 98.79% | 98.54% | 98.07% | 90.58% | 89.74% |
| Shared ligand | 99.78% | 95.74% | 99.75% | 99.69% | 99.59% | 99.43% | 92.33% | 93.51% |
| Shared protein | 99.40% | 93.10% | 99.37% | 99.30% | 99.12% | 98.71% | 91.94% | 86.99% |

At this endpoint Qwen is 3.9–6.3 percentage points above LoQI; 3 of four molecule-bootstrap intervals exclude zero. It is 6.3–12.4 points above the two RDKit controls. Qwen versus the 75/25 Qwen/LoQI mixture is much closer (-0.18 to +0.10 points).

![Coverage across candidate budgets](figures/coverage_budget.png)

### 3.2 Where the generators actually separate

The headline coverage metric is deliberately simple: did the fixed-size library contain at least one valid match? It gives the same success score to a query with one matching conformer and a query with hundreds. Consequently, easy and large-budget cells saturate and hide differences in how the generators distribute their conformers.

The table below puts breadth and density side by side at the predeclared 4/4, 0.5 Å, K=1,000 reference setting. Coverage measures how many different hypotheses are reached. Valid-hit fraction measures the fraction of the original 1,000 attempted slots that are valid matches, averaged with the same hierarchy. A positive difference favors Qwen; a negative hit-fraction difference favors LoQI.

| Family | Qwen coverage | LoQI coverage | Coverage difference | Qwen valid-hit fraction | LoQI valid-hit fraction | Hit-fraction difference |
| --- | --- | --- | --- | --- | --- | --- |
| Individual ligand | 98.33% | 94.39% | +3.94 pp | 31.99% | 40.26% | -8.28 pp |
| Individual interaction | 98.79% | 94.77% | +4.02 pp | 28.49% | 36.89% | -8.40 pp |
| Shared ligand | 99.78% | 95.74% | +4.03 pp | 39.84% | 47.51% | -7.68 pp |
| Shared protein | 99.40% | 93.10% | +6.31 pp | 27.55% | 31.21% | -3.65 pp |

This is the main generator divide: Qwen is broader, but LoQI is denser. The two statements are not contradictory. LoQI can place more matching conformers around common/easier hypotheses while entirely missing a larger number of other hypotheses; Qwen can spread fewer hits over a broader set.

The following counts use every primary-grid cell—four families × seven feature requirements × three radii × four budgets = 336 cells—not a selection of the largest gaps. The same molecules contribute to many cells, and the exploratory intervals are not multiplicity-adjusted, so these counts describe the grid rather than supplying 336 independent tests.

| Comparator | Grid cells | Qwen higher | Equal | Comparator higher | Interval favors Qwen | Interval includes zero | Interval favors comparator |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoQI | 336 | 279 | 6 | 51 | 83 | 241 | 12 |
| RDKit raw | 336 | 302 | 26 | 8 | 210 | 126 | 0 |
| RDKit minimized | 336 | 260 | 35 | 41 | 112 | 219 | 5 |

Qwen is numerically above LoQI in most cells, but 243/336 Qwen–LoQI intervals include zero and 51 cells numerically favor LoQI. Thus the full grid does not support a clean universal ranking between the two learned generators. Separation from RDKit raw is stronger and more consistent.

A prespecified harder setting, 6/6 features at 0.5 Å and K=1,000, reduces saturation:

| Family | N | Qwen | LoQI | RDKit raw | RDKit minimized |
| --- | --- | --- | --- | --- | --- |
| Individual ligand | 21 | 84.92% | 79.37% | 61.27% | 60.63% |
| Individual interaction | 18 | 85.76% | 79.72% | 46.07% | 60.91% |
| Shared ligand | 19 | 92.70% | 89.85% | 66.71% | 68.83% |
| Shared protein | 11 | 88.03% | 75.82% | 53.64% | 55.36% |

The harder setting creates large numerical separation from both RDKit controls. Qwen also exceeds LoQI in all four family means, but only 1/4 paired Qwen–LoQI intervals excludes zero. The variable-size full hypotheses sometimes reverse the Qwen/LoQI ordering, but those cells often contain only a handful of eligible molecules and are not a stable basis for declaring LoQI universally better.

![Qwen-minus-LoQI separation across the complete primary grid](figures/generator_separation_heatmap.png)

### 3.3 Paired separation and denominator checks

Paired Qwen-minus-comparator differences use molecules—not queries—as the resampling unit. Positive values favor Qwen; intervals are exploratory and unadjusted for searching the grid.

| Family | Comparator | Qwen − comparator, pp [interval] | Qwen better | Tied | Comparator better | N |
| --- | --- | --- | --- | --- | --- | --- |
| Individual interaction | LoQI | +4.02 [+0.45, +9.39] | 6 | 15 | 1 | 22 |
| Individual interaction | Q90/L10 | -0.03 [-0.29, +0.17] | 7 | 14 | 1 | 22 |
| Individual interaction | Q75/L25 | +0.00 [-0.47, +0.36] | 7 | 14 | 1 | 22 |
| Individual interaction | RDKit raw | +8.21 [+3.88, +13.52] | 12 | 10 | 0 | 22 |
| Individual interaction | RDKit minimized | +9.05 [+4.06, +14.27] | 14 | 7 | 1 | 22 |
| Individual ligand | LoQI | +3.94 [+0.45, +8.64] | 7 | 14 | 1 | 22 |
| Individual ligand | Q90/L10 | -0.18 [-0.58, +0.10] | 11 | 9 | 2 | 22 |
| Individual ligand | Q75/L25 | -0.18 [-0.78, +0.25] | 10 | 10 | 2 | 22 |
| Individual ligand | RDKit raw | +7.42 [+3.64, +11.82] | 12 | 10 | 0 | 22 |
| Individual ligand | RDKit minimized | +9.24 [+5.30, +13.79] | 16 | 6 | 0 | 22 |
| Shared ligand | LoQI | +4.03 [+0.22, +11.26] | 5 | 15 | 0 | 20 |
| Shared ligand | Q90/L10 | +0.03 [+0.00, +0.08] | 4 | 16 | 0 | 20 |
| Shared ligand | Q75/L25 | +0.08 [+0.00, +0.21] | 3 | 17 | 0 | 20 |
| Shared ligand | RDKit raw | +7.44 [+3.00, +12.50] | 9 | 11 | 0 | 20 |
| Shared ligand | RDKit minimized | +6.27 [+2.33, +11.47] | 8 | 12 | 0 | 20 |
| Shared protein | LoQI | +6.31 [-0.00, +17.14] | 3 | 11 | 0 | 14 |
| Shared protein | Q90/L10 | +0.03 [+0.00, +0.08] | 5 | 9 | 0 | 14 |
| Shared protein | Q75/L25 | +0.10 [+0.00, +0.25] | 5 | 9 | 0 | 14 |
| Shared protein | RDKit raw | +7.47 [+1.48, +14.68] | 5 | 9 | 0 | 14 |
| Shared protein | RDKit minimized | +12.41 [+4.29, +21.85] | 7 | 7 | 0 | 14 |

Restricting the endpoint to hypotheses compatible with at least one selected native pose (individual) or at least one held-out native pose (shared) gives:

| Family | Qwen | LoQI | Q90/L10 | Q75/L25 | Q50/L50 | Q25/L75 | RDKit raw | RDKit minimized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Individual ligand | 98.33% | 94.39% | 98.51% | 98.52% | 98.39% | 98.06% | 90.91% | 89.09% |
| Individual interaction | 98.79% | 94.77% | 98.82% | 98.79% | 98.54% | 98.07% | 90.58% | 89.74% |
| Shared ligand | 99.78% | 96.17% | 99.77% | 99.74% | 99.69% | 99.58% | 93.53% | 93.84% |
| Shared protein | 99.76% | 94.05% | 99.73% | 99.68% | 99.55% | 99.27% | 93.37% | 88.30% |

Using only molecules shared across all four families gives:

| Family | Qwen | LoQI | Q90/L10 | Q75/L25 | Q50/L50 | Q25/L75 | RDKit raw | RDKit minimized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Individual ligand | 97.86% | 91.90% | 98.14% | 98.16% | 98.01% | 97.56% | 87.62% | 86.19% |
| Individual interaction | 99.29% | 92.74% | 99.17% | 99.01% | 98.58% | 97.87% | 88.10% | 86.95% |
| Shared ligand | 99.68% | 94.08% | 99.64% | 99.56% | 99.42% | 99.19% | 90.48% | 91.67% |
| Shared protein | 99.40% | 93.10% | 99.37% | 99.30% | 99.12% | 98.71% | 91.94% | 86.99% |

The Qwen-heavy profile survives both checks, so the headline separation is not explained solely by changing query availability or native-incompatible shared hypotheses.

### 3.4 Do fixed mixtures add complementary coverage?

Mixture complementarity was evaluated against the better pure Qwen/LoQI probability for each molecule, which is stricter than comparing a mixture with the average of the pure methods. At K=1,000:

| Family | Mixture | Mean gain | Better | Tied | Worse | N |
| --- | --- | --- | --- | --- | --- | --- |
| Individual interaction | Q90/L10 | -0.12 pp | 0 | 14 | 8 | 22 |
| Individual interaction | Q75/L25 | -0.15 pp | 1 | 14 | 7 | 22 |
| Individual interaction | Q50/L50 | -0.40 pp | 1 | 14 | 7 | 22 |
| Individual interaction | Q25/L75 | -0.87 pp | 1 | 12 | 9 | 22 |
| Individual ligand | Q90/L10 | -0.27 pp | 1 | 9 | 12 | 22 |
| Individual ligand | Q75/L25 | -0.27 pp | 1 | 10 | 11 | 22 |
| Individual ligand | Q50/L50 | -0.40 pp | 1 | 11 | 10 | 22 |
| Individual ligand | Q25/L75 | -0.73 pp | 1 | 10 | 11 | 22 |
| Shared ligand | Q90/L10 | -0.03 pp | 0 | 16 | 4 | 20 |
| Shared ligand | Q75/L25 | -0.08 pp | 0 | 17 | 3 | 20 |
| Shared ligand | Q50/L50 | -0.19 pp | 0 | 16 | 4 | 20 |
| Shared ligand | Q25/L75 | -0.34 pp | 0 | 15 | 5 | 20 |
| Shared protein | Q90/L10 | -0.03 pp | 0 | 9 | 5 | 14 |
| Shared protein | Q75/L25 | -0.10 pp | 0 | 9 | 5 | 14 |
| Shared protein | Q50/L50 | -0.28 pp | 0 | 10 | 4 | 14 |
| Shared protein | Q25/L75 | -0.70 pp | 0 | 10 | 4 | 14 |

Across all four budgets at 4/4 and 0.5 Å, 0/48 family/mixture cells had a positive mean gain over the molecule-wise better pure method; the range was -3.59 to -0.01 percentage points. Thus the experiment supports small-budget aggregate smoothing by mixtures, but not consistent molecule-level complementarity.

### 3.5 Shared-hypothesis robustness

The primary shared arm used two construction poses with all-pose support. Secondary rows change the number of construction poses and support rule. Cohort size N changes with eligibility, so this is a robustness check rather than a pure paired causal comparison.

| Family | Construction/support | N | Qwen | LoQI | Q90/L10 | Q75/L25 | RDKit raw | RDKit minimized |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shared ligand | 2 poses / all | 20 | 99.78% | 95.74% | 99.75% | 99.69% | 92.33% | 93.51% |
| Shared protein | 2 poses / all | 14 | 99.40% | 93.10% | 99.37% | 99.30% | 91.94% | 86.99% |
| Shared ligand | 3 poses / all | 18 | 99.32% | 95.56% | 99.32% | 99.32% | 90.68% | 90.68% |
| Shared ligand | 3 poses / ≥2/3 | 18 | 99.38% | 95.80% | 99.38% | 99.35% | 91.17% | 89.32% |
| Shared protein | 3 poses / all | 10 | 99.33% | 91.67% | 99.32% | 99.33% | 91.67% | 85.00% |
| Shared protein | 3 poses / ≥2/3 | 13 | 100.00% | 93.59% | 99.96% | 99.89% | 88.95% | 75.46% |

Qwen and Qwen-heavy recipes remain near saturation across the shared variants. LoQI and especially RDKit minimized are more sensitive in the protein-shared arm.

The tolerance map below shows why loose or omitted-feature queries provide little separation: many cells saturate at 0.75–1.0 Å. Full hypotheses, 6/6, and the 0.5 Å radius retain the most discrimination.

![Equal Qwen/LoQI coverage by query requirement and tolerance](figures/query_tolerance_heatmap.png)

### 3.6 Robustness across neighboring settings

Exact unique wins and tied-maximum appearances across 3/3, 4/4, and 5/5; all three radii; and budgets 500 and 1,000 are shown below. There are 18 cells per family, and multiple recipes may share a maximum.

| Family | Recipe | Unique wins | Tied maxima | Total maxima |
| --- | --- | --- | --- | --- |
| Individual interaction | LoQI | 0 | 1 | 1 |
| Individual interaction | Qwen | 0 | 6 | 6 |
| Individual interaction | Q25/L75 | 7 | 7 | 14 |
| Individual interaction | Q50/L50 | 1 | 7 | 8 |
| Individual interaction | Q75/L25 | 2 | 6 | 8 |
| Individual interaction | Q90/L10 | 1 | 5 | 6 |
| Individual interaction | RDKit minimized | 0 | 4 | 4 |
| Individual interaction | RDKit raw | 0 | 2 | 2 |
| Individual ligand | Qwen | 3 | 7 | 10 |
| Individual ligand | Q25/L75 | 0 | 5 | 5 |
| Individual ligand | Q50/L50 | 2 | 7 | 9 |
| Individual ligand | Q75/L25 | 5 | 8 | 13 |
| Individual ligand | Q90/L10 | 0 | 7 | 7 |
| Individual ligand | RDKit minimized | 0 | 3 | 3 |
| Individual ligand | RDKit raw | 0 | 3 | 3 |
| Shared ligand | Qwen | 2 | 10 | 12 |
| Shared ligand | Q25/L75 | 0 | 8 | 8 |
| Shared ligand | Q50/L50 | 1 | 9 | 10 |
| Shared ligand | Q75/L25 | 2 | 9 | 11 |
| Shared ligand | Q90/L10 | 2 | 10 | 12 |
| Shared ligand | RDKit minimized | 0 | 5 | 5 |
| Shared ligand | RDKit raw | 0 | 3 | 3 |
| Shared protein | Qwen | 3 | 11 | 14 |
| Shared protein | Q25/L75 | 0 | 8 | 8 |
| Shared protein | Q50/L50 | 0 | 10 | 10 |
| Shared protein | Q75/L25 | 2 | 10 | 12 |
| Shared protein | Q90/L10 | 2 | 11 | 13 |
| Shared protein | RDKit raw | 0 | 3 | 3 |

The large number of tied maxima is important: the grid does not justify declaring small numerical differences among Qwen-heavy recipes to be universal performance differences.

### 3.7 Validity changes the usable pool

| Method | Supplied | PB pass | Identity pass | Final valid | Valid yield | Native match among valid |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen | 22,000 | 20,347 | 21,275 | 20,063 | 91.20% | 56.63% |
| LoQI | 22,000 | 19,948 | 21,479 | 19,772 | 89.87% | 64.74% |
| RDKit raw | 22,000 | 22,000 | 22,000 | 22,000 | 100.00% | 56.86% |
| RDKit minimized | 22,000 | 21,999 | 22,000 | 21,999 | 100.00% | 61.37% |

LoQI has the highest mean native-match fraction among its valid entries, but lower molecule-weighted at-least-one-hit coverage than Qwen. This pattern is consistent with LoQI matches being more concentrated in easier hypotheses, whereas Qwen covers more of the difficult query distribution. RDKit retains essentially every slot but does not convert that validity advantage into higher pharmacophore coverage.

### 3.8 Diversity across all 22 molecules

The table reports effective cluster counts at a 0.5 Å greedy clustering radius. Diversity used 20 fixed, query-independent draws per recipe and budget, symmetry-aware heavy-atom RMSD, and only PB+identity-valid conformers. Valid yield remains relative to the original candidate budget; there is no refilling.

| Recipe | K=20 | K=100 | K=500 | K=1,000 | Valid yield at K=1,000 |
| --- | --- | --- | --- | --- | --- |
| Qwen | 12.58 | 44.62 | 144.00 | 233.19 | 91.20% |
| LoQI | 7.16 | 18.52 | 46.02 | 66.72 | 89.87% |
| Q90/L10 | 12.54 | 43.49 | 136.68 | 220.03 | 91.06% |
| Q75/L25 | 12.10 | 39.20 | 117.42 | 185.09 | 90.87% |
| Q50/L50 | 10.51 | 31.05 | 85.37 | 131.76 | 90.53% |
| Q25/L75 | 8.80 | 24.17 | 62.36 | 92.97 | 90.22% |
| RDKit raw | 10.45 | 29.64 | 79.66 | 120.13 | 100.00% |
| RDKit minimized | 8.95 | 22.12 | 57.94 | 89.27 | 100.00% |

![Effective conformational diversity across budgets](figures/diversity_budget.png)

Qwen has the largest effective diversity at every budget. Increasing the LoQI fraction progressively lowers diversity. RDKit minimization also reduces diversity relative to raw RDKit, while not improving the primary coverage endpoint.

### 3.9 Joint coverage–diversity profile

![Coverage–diversity profile at K=1,000](figures/coverage_diversity_tradeoff.png)

No combined score was invented. Qwen occupies the strongest observed coverage–diversity position, while RDKit provides a validity advantage and the mixtures interpolate between Qwen and LoQI.

## 4. Conclusion

1. **There is no clean universal Qwen-versus-LoQI winner.** Most full-grid paired intervals are inconclusive, and the ordering changes in some stringent variable-size hypotheses.

2. **The reproducible generator divide is breadth versus density.** Qwen reaches more distinct hypotheses and has much greater conformational diversity; LoQI generally supplies a higher fraction of matching conformers for the hypotheses it reaches.

3. **Recommended breadth-oriented single-source default: Qwen.** It is highest or effectively tied in three of four reference cells, exceeds both RDKit controls at the primary endpoint, and has the largest effective diversity. LoQI is a defensible density-oriented choice when repeated matches around covered hypotheses are more valuable than breadth.

4. **Mixtures help small-budget aggregate coverage, but not consistently.** Q50/L50 or Q75/L25 improves the K=20 family means, yet no tested mixture has positive mean gain over the molecule-wise better pure method across the 48 family/budget cells.

5. **The additional tradeoff is validity versus breadth.** Qwen retains 91.2% valid yield, compared with essentially 100% for RDKit, but its surviving pool covers more pharmacophore hypotheses and substantially more conformational clusters.

6. **Shared hypotheses support the same overall profile.** Qwen-heavy recipes remain strong under ligand- and protein-aligned shared models, native-compatible strata, common cohorts, and secondary support rules.

The panel contains 22 identities and the experiment is exploratory. It supports Qwen as the clearest starting source for a broad and diverse pharmacophore-relevant training set, not a claim that Qwen is universally better on every meaningful property.

## 5. Execution and validation

All 22 screening and 22 diversity shards completed; the final matrices contain zero processing failures. Screening consumed 12871.1 aggregate shard-seconds, and the slowest parallel shard took 1159.9 seconds. Candidate axes, query axes, source hashes, database hashes, validity masks, and raw/gated hit totals were verified end to end.

Long-lived native CDPL processes segfaulted for Cyclothiazide. Its final matrix was reconstructed from gap-free, hash-checked source/query ranges and passed the same frozen-input and axis checks. `provenance/execution_retries.json` records every retry; no partial attempt was accepted as a result.

## 6. Interpretation limits

This is exploratory dataset-strategy analysis on 22 selected identities, not prospective validation of the prior Qwen/LoQI selection and not a virtual-screening enrichment study. The main shared analysis is within-ligand transfer to held-out PDB structures. The optional cross-ligand PPAR-gamma arm was not run and contributes no evidence here. Shared-hypothesis incompatibility is an availability fact, not generator failure.

The study does not demonstrate that a future pharmacophore-conditioned model will improve: that would require training and independently testing such a model. It also does not support a universal weighted coverage/diversity score or claims beyond this panel and protocol.

## 7. Result files and reproduction

The complete grid is in `tables/coverage_summary.csv`; denominator-controlled checks are in `tables/native_compatible_coverage_summary.csv` and `tables/common_cohort_coverage_summary.csv`; query feature and extent strata are in `tables/query_diagnostics.csv`; molecule-paired profiles are in `tables/per_molecule_coverage.csv` and `tables/paired_recipe_differences.csv`. Query/reference exclusion manifests preserve every denominator.

```bash
source .venv/bin/activate
python -m casf_benchmark.cli.cdpkit_plinder22_exploration inventory
python -m casf_benchmark.cli.cdpkit_plinder22_exploration references
python -m casf_benchmark.cli.cdpkit_plinder22_exploration queries
python -m casf_benchmark.cli.cdpkit_plinder22_exploration databases
python -m casf_benchmark.cli.cdpkit_plinder22_exploration validate
python -m casf_benchmark.cli.cdpkit_plinder22_exploration screens
python -m casf_benchmark.cli.cdpkit_plinder22_exploration diversities
python -m casf_benchmark.cli.cdpkit_plinder22_exploration summarize
```

These stages are resumable and validate existing artifact hashes before reuse. If the Cyclothiazide native failure recurs from a clean run, the exact accepted source/range manifests under `screening_sources/` and `screening_source_ranges/` plus `provenance/execution_retries.json` document the deterministic recovery.
