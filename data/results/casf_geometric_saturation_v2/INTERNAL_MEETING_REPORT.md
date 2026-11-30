# Deriving rotatable-bond-dependent conformer-generation budgets

## Internal analysis report

### Executive summary

After selecting a 75:25 Qwen–LoQI generator mixture, we asked a practical
production question: **how many conformers should be generated for each ligand
before additional generation becomes mostly geometrically redundant?**

The analysis used all 1,044 selected CASF reference ligands. Rather than asking
only whether one generated conformer recovered a known structure, it measured
how many genuinely new geometric states continued to appear as the generation
budget increased.

At the central 0.75 Å definition of a distinct geometric state, the resulting
operational rule is:

| Strict rotatable bonds | Generation budget | Interpretation |
| ---: | ---: | :--- |
| 0–2 | 10 | Stopping criterion met |
| 3 | 150 | Stopping criterion met |
| 4 | 800 | Stopping criterion met |
| 5+ | 1,000 | Computational cap; saturation not demonstrated |

Applied to the CASF cohort, this rule requires **521,830 generation attempts**
instead of **1,044,000**, a reduction of **522,170 attempts, or 50.02%**.

The important limitation is that 1,000 is only a cap for ligands with five or
more rotatable bonds. The experiment does not show that those ligands are
saturated at 1,000.

---

## 1. Why recovery alone does not answer the budget question

Recovery measures whether at least one generated conformer is sufficiently
close to a known experimental structure. That is important, but it does not
measure whether the full generated ensemble contains many different geometries
or mostly repeats the same geometry.

For the final dataset-generation decision, the relevant question is therefore
not only:

> Did we recover a known structure?

It is also:

> If we generate another 100 conformers, how many previously unseen geometric
> states do we obtain?

This second quantity directly measures the marginal geometric value of
continued generation.

---

## 2. How the conformer budget was calculated

![How a conformer budget was selected](figures/meeting_00_budget_method.png)

**Figure 1. Budget-selection procedure.** The calculation was performed
separately for every exact strict rotatable-bond count before any counts were
merged into ranges.

For each ligand:

1. A deterministic 75:25 stream of Qwen and LoQI attempts was constructed.
2. Valid conformers were processed in stream order.
3. A conformer was counted as a new geometric state when its symmetry-aware
   heavy-atom RMSD was at least the selected threshold from every earlier greedy
   cluster representative.
4. After a budget of `K` attempts, the analysis counted the new states found in
   attempts `K + 1` through `K + 100`.

The tested budgets were:

`10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1,000`.

The calculation was repeated at RMSD thresholds of 0.50, 0.75, and 1.00 Å.

### Operational stopping rule

The primary rule was:

> Select the smallest tested budget for which the 75th percentile is at most
> five new states in the next 100 attempts, and for which the value remains at
> most five at every larger tested budget.

In plain language, for at least three quarters of the ligands in an exact
rotatable-bond class, another 100 generation attempts add no more than five new
geometric states.

The second requirement—remaining below the cutoff at larger tested budgets—keeps
one unusually quiet 100-attempt block from being interpreted as saturation.

The choices are intentionally transparent:

- **Five new states per 100 attempts** is a 5% marginal-novelty cutoff.
- **The 75th percentile** is more conservative than using only the median
  ligand.
- **0.75 Å** is used as the central geometric resolution, while 0.50 and 1.00 Å
  show how sensitive the conclusion is to the state definition.

---

## 3. Exact rotatable-bond results at 0.75 Å

![Exact 0.75 Å budget derivation](figures/meeting_02_0p75_budget_derivation.png)

**Figure 2. Exact-bond derivation of the 0.75 Å budgets.** Each cell is the 75th
percentile number of new geometric states found in the next 100 attempts. White
circles show the first tested budget that passes the stopping rule and continues
to pass at all larger budgets. Crosses indicate that the rule was not reached by
1,000 attempts.

The values were first calculated independently for every strict rotatable-bond
count:

| Exact strict rotatable bonds | Ligands | Smallest sustained budget at 0.75 Å |
| ---: | ---: | ---: |
| 0 | 55 | 10 |
| 1 | 111 | 10 |
| 2 | 177 | 10 |
| 3 | 180 | 150 |
| 4 | 148 | 800 |
| 5 | 131 | >1,000 |
| 6 | 101 | >1,000 |
| 7 | 54 | >1,000 |
| 8 | 41 | >1,000 |
| 9 | 16 | >1,000 |
| 10 | 11 | >1,000 |
| 11 | 8 | >1,000 |
| 12 | 5 | >1,000 |
| 13 | 4 | >1,000 |
| 14 | 1 | >1,000 |
| 17 | 1 | >1,000 |

The pattern is clear without fitting or smoothing:

- Counts 0, 1, and 2 all pass at the smallest tested budget of 10.
- Count 3 requires 150 attempts.
- Count 4 requires 800 attempts.
- No exact count from 5 upward reaches the criterion within 1,000 attempts.

A value of 10 means that 10 already passed the test. Because 10 was the
smallest tested budget, it should not be presented as the mathematically exact
minimum.

Similarly, `>1,000` means the stopping rule was not demonstrated within the
available pool. It does not mean the true stopping budget is exactly 1,000.

---

## 4. Sensitivity to the RMSD definition of a geometric state

![Exact stopping budgets across thresholds](figures/meeting_01_exact_stopping_budgets.png)

**Figure 3. Exact stopping budgets across geometric resolutions.** Gray cells
did not satisfy the stopping rule by 1,000 attempts.

The RMSD threshold changes what is considered geometrically new:

- At **0.50 Å**, small coordinate changes count as new states. Novelty therefore
  persists much longer.
- At **1.00 Å**, more conformers are grouped into the same state. Apparent
  saturation therefore occurs earlier.
- **0.75 Å** provides a central operating point between these two definitions.

| Exact strict rotatable bonds | Ligands | 0.50 Å | 0.75 Å | 1.00 Å |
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

This threshold analysis prevents the final tiers from being presented as a
universal physical truth. They are an operational rule under an explicitly
defined geometric resolution.

---

## 5. How the exact counts were merged into production tiers

![Final 0.75 Å production tiers](figures/meeting_03_0p75_tier_table.png)

**Figure 4. Final 0.75 Å production tiers.** The exact-count evidence is retained
in the third column so that every merged range can be traced back to its source
result.

The ranges were created only after the exact-count calculation:

1. Counts 0, 1, and 2 were merged because all three passed at 10 attempts.
2. Count 3 remained separate because its budget increased to 150.
3. Count 4 remained separate because its budget increased again to 800.
4. Counts 5 and above were grouped as an unresolved high-flexibility tail. They
   were not merged because they showed identical behavior; they were merged
   because none established a finite stopping budget within the available pool.

The complete grouped result is:

| Strict rotatable bonds | Ligands | Exact-count evidence | Tier budget | Median new states in next 100 | 75th percentile | Ligands with ≤5 new states | Interpretation |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 0–2 | 343 | 0: 10; 1: 10; 2: 10 | 10 | 1 | 2 | 299/343 | Criterion met |
| 3 | 180 | 3: 150 | 150 | 1.5 | 5 | 143/180 | Criterion met |
| 4 | 148 | 4: 800 | 800 | 2 | 5 | 114/148 | Criterion met |
| 5+ | 373 | 5–17: >1,000 | 1,000 | 12 | 27 | 118/373 | Cap; not saturated |

The last row is qualitatively different from the first three. Its 75th
percentile is 27 new states per next 100 attempts, well above the cutoff of 5.
The 1,000 value is therefore a practical maximum, not a saturation estimate.

---

## 6. Generation-cost impact

![Generation cost comparison](figures/meeting_04_workload_comparison.png)

**Figure 5. Total attempts required for the 1,044-ligand CASF composition.**
Groups that did not reach the stopping criterion remain at the 1,000-attempt
cap.

| Policy | Total attempts | Attempts avoided | Reduction |
| :--- | ---: | ---: | ---: |
| 1,000 for every ligand | 1,044,000 | 0 | 0% |
| 0.50 Å rule | 724,785 | 319,215 | 30.58% |
| 0.75 Å rule | 521,830 | 522,170 | 50.02% |
| 1.00 Å rule | 339,760 | 704,240 | 67.46% |

The 0.75 Å rule reduces generation by approximately half while preserving a
finer definition of geometric difference than the more aggressive 1.00 Å rule.
The savings come primarily from avoiding redundant generation for rigid
ligands; the unresolved 5+ group remains at the full cap.

---

## 7. Recommended internal-meeting narrative

The result can be presented in five steps:

### Step 1: State the practical problem

> We already selected the 75:25 generator mixture. Now we need to decide how
> many conformers to generate for each ligand. Using 1,000 for everything is
> simple, but it is clearly wasteful for rigid molecules.

### Step 2: Define what “enough” means

> After generating K attempts, we examine the next 100. If those 100 attempts
> produce almost no new geometric states, continued generation has low marginal
> value. We use at most five new states for the 75th-percentile ligand as the
> operational cutoff.

### Step 3: Show exact bond counts before ranges

> We did not assume the bond ranges in advance. At 0.75 Å, exact counts zero,
> one, and two all pass at 10; count three passes at 150; count four passes at
> 800; and counts five and above do not pass by 1,000.

### Step 4: Derive the tiers transparently

> Because zero through two behave the same, they can be merged. Three and four
> remain separate because their budgets are clearly different. Five and above
> remain at the 1,000 cap because the data do not demonstrate saturation.

### Step 5: End with the practical impact

> This adaptive rule cuts the generation workload by 50.02% for the CASF
> composition, without pretending that highly flexible ligands are saturated.

---

## 8. Interpretation and limitations

This experiment supports a practical, generator-specific rule of thumb. It does
not prove complete sampling of physical conformational space.

The main limitations are:

- Results are conditional on the selected Qwen and LoQI generators and their
  75:25 allocation.
- Geometric states are defined using greedy, symmetry-aware heavy-atom RMSD
  clustering and therefore depend on stream order.
- The current calculation uses one deterministic stream order. A stronger
  manuscript analysis should add order replicates or bootstrap uncertainty.
- PoseBusters-rejected structures were represented as empty attempt slots. The
  rule therefore measures useful geometric novelty per generation attempt, not
  only duplicate rate among valid conformers.
- The high-flexibility tail is sparse: only 16 ligands have 9 rotatable bonds,
  11 have 10, and fewer than 10 ligands occur at every higher exact count.
- The analysis measures generator-accessible novelty, not complete
  thermodynamic conformational space.

### Claims to avoid

- Do not claim that the complete conformational space was covered.
- Do not claim that 1,000 is sufficient for ligands with five or more rotatable
  bonds.
- Do not describe the bond ranges as predefined.
- Do not present 0.75 Å as uniquely correct; show 0.50 and 1.00 Å as resolution
  sensitivity.

---

## 9. Final conclusion

The experiment supports an adaptive conformer-generation policy rather than a
universal count. Rigid ligands rapidly exhaust the geometries accessible to the
selected generators, whereas flexible ligands continue to produce new states at
much larger budgets.

At a 0.75 Å definition of a distinct geometric state, the data support budgets
of **10, 150, and 800 attempts** for ligands with **0–2, 3, and 4 strict
rotatable bonds**, respectively. Ligands with **five or more rotatable bonds**
should retain a **1,000-attempt computational cap**, explicitly described as a
cap rather than evidence of saturation.

---

## Reproducibility and source data

- Complete per-ligand measurements:
  `tables/per_ligand_novelty.csv`
- Exact rotatable-bond summaries:
  `tables/novelty_by_rotatable_bond.csv`
- Complete stopping-rule sensitivity table:
  `tables/budget_rules_by_rotatable_bond.csv`
- Meeting exact-budget table:
  `tables/meeting_exact_stopping_budgets.csv`
- Meeting tier-derivation table:
  `tables/meeting_0p75_tier_derivation.csv`
- Analysis script:
  `../../../scripts/analyze_casf_geometric_saturation.py`
- Figure-generation script:
  `../../../scripts/build_casf_saturation_meeting_figures.py`
