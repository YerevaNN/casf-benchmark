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

At the central 0.75 Å definition of a distinct geometric state, the updated
operational rule is:

| Strict rotatable bonds | Generation budget | Interpretation |
| ---: | ---: | :--- |
| 0–2 | 10 | Stopping criterion met |
| 3 | 100 | Stopping criterion met for exactly 75% of ligands |
| 4 | 800 | Stopping criterion met |
| 5+ | 1,000 | Computational cap; saturation not demonstrated |

Applied to the CASF cohort, this rule requires **512,830 generation attempts**
instead of **1,044,000**, a reduction of **531,170 attempts, or 50.88%**.

The original calculation used an interpolated 75th percentile and returned 150
for the three-bond group. A follow-up sensitivity analysis showed that exactly
135 of 180 three-bond ligands already pass at 100 attempts. The updated rule
therefore states the intended population requirement directly: at least 75% of
ligands must add no more than five states in the next 100 attempts. This removes
the interpolation artifact and changes the three-bond recommendation from 150
to 100.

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

In concrete terms, the first valid conformer is the first state. Each later
valid conformer is aligned to every previously accepted state. If it is less
than the selected RMSD threshold from any accepted state, it is a geometric
repeat. If it is at least the threshold from every accepted state, it is one new
state and becomes a comparison state for later conformers. For example, if a
ligand has 73 states after `K` attempts and five conformers in the next 100 are
at least 0.75 Å from all states accepted before them, the state count grows from
73 to 78 and the marginal novelty is five new states per 100 attempts.

This is a reproducible, order-dependent geometric coverage proxy. It does not
claim that each state is a separate physical energy basin. Energy and recovery
of the experimental reference are not used to decide whether a state is new.

The tested budgets were:

`10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1,000`.

The calculation was repeated at RMSD thresholds of 0.50, 0.75, and 1.00 Å.

### Operational stopping rule

The updated primary rule is:

> Select the smallest tested budget for which at least 75% of ligands add no
> more than five new states in the next 100 attempts, and for which at least 75%
> continue to pass at every larger tested budget.

In plain language, for at least three quarters of the ligands in an exact
rotatable-bond class, another 100 generation attempts add no more than five new
geometric states.

The second requirement—remaining below the cutoff at larger tested budgets—keeps
one unusually quiet 100-attempt block from being interpreted as saturation.

The choices are intentionally transparent:

- **Five new states per 100 attempts** is a 5% marginal-novelty cutoff.
- **75% ligand coverage** is a stated operating target between a median-only
  rule and a tail-dominated 90–95% rule. It is a policy choice, not a constant
  discovered by the data.
- **0.75 Å** is used as the central geometric resolution, while 0.50 and 1.00 Å
  show how sensitive the conclusion is to the state definition.

---

## 3. Exact rotatable-bond results at 0.75 Å

![Exact 0.75 Å budget derivation](figures/meeting_02_0p75_budget_derivation.png)

**Figure 2. Original interpolated-percentile derivation of the 0.75 Å budgets.**
Each cell is the interpolated 75th-percentile number of new geometric states
found in the next 100 attempts. This figure is retained to make the original
150-attempt result traceable. The direct-coverage update below changes only the
three-bond result, from 150 to 100.

The values were first calculated independently for every strict rotatable-bond
count:

| Exact strict rotatable bonds | Ligands | Original interpolated percentile | Updated direct 75% coverage |
| ---: | ---: | ---: | ---: |
| 0 | 55 | 10 | 10 |
| 1 | 111 | 10 | 10 |
| 2 | 177 | 10 | 10 |
| 3 | 180 | 150 | 100 |
| 4 | 148 | 800 | 800 |
| 5 | 131 | >1,000 | >1,000 |
| 6 | 101 | >1,000 | >1,000 |
| 7 | 54 | >1,000 | >1,000 |
| 8 | 41 | >1,000 | >1,000 |
| 9 | 16 | >1,000 | >1,000 |
| 10 | 11 | >1,000 | >1,000 |
| 11 | 8 | >1,000 | >1,000 |
| 12 | 5 | >1,000 | >1,000 |
| 13 | 4 | >1,000 | >1,000 |
| 14 | 1 | >1,000 | >1,000 |
| 17 | 1 | >1,000 | >1,000 |

The pattern is clear without fitting or smoothing:

- Counts 0, 1, and 2 all pass at the smallest tested budget of 10.
- Count 3 requires 100 attempts under direct 75% coverage.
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

## 5. Sensitivity to the stopping-rule choices

The stopping rule also contains three heuristic choices: the number of new
states considered small, the size of the future block, and the fraction of
ligands that must pass. All three were varied rather than treating 5, 100, and
75% as uniquely correct.

![Sensitivity to novelty cutoff and look-ahead window](../casf_geometric_saturation_parameter_sensitivity_v1/figures/parameter_sensitivity_heatmap.png)

**Figure 4. Sensitivity to the novelty cutoff and look-ahead window.** Gray cells
did not satisfy the rule by 1,000. The allowed state count is normalized per 100
attempts, so a 5% rate means 2.5 states over 50 attempts, 5 over 100, or 10 over
200. The 100-attempt window is not uniquely favorable; it produces results
between the 50- and 200-attempt alternatives. The novelty cutoff has the larger
effect.

With the cutoff fixed at five new states per 100 attempts:

| Exact bonds | 50-attempt window | 100-attempt window | 200-attempt window |
| ---: | ---: | ---: | ---: |
| 0 | 10 | 10 | 10 |
| 1 | 10 | 10 | 10 |
| 2 | 30 | 10 | 10 |
| 3 | 200 | 150 | 80 |
| 4 | 900 | 800 | 800 |
| 5+ | >1,000 | >1,000 | >1,000 |

These values use the original interpolated 75th percentile so that only the
window changes. At a fixed 100-attempt window, changing the allowable novelty
from 2.5 to 5 to 10 new states per 100 changes the three-bond budget from 400 to
150 to 40 and the four-bond budget from >1,000 to 800 to 400. Thus the novelty
cutoff is the larger judgment call.

![Sensitivity to ligand coverage and percentile interpolation](../casf_geometric_saturation_parameter_sensitivity_v1/figures/coverage_sensitivity_heatmap.png)

**Figure 5. Sensitivity to the required fraction of ligands.** The right panel
implements the claim directly as the fraction of ligands with no more than five
new states in the next 100 attempts. The left panel shows the interpolated
percentile calculation. They differ at three bonds and 75%: exactly 135 of 180
ligands pass at budget 100, but percentile interpolation gives 5.25 states and
therefore delays the original result to 150.

The direct-coverage results are:

| Exact bonds | 50% pass | 75% pass | 80% pass | 90% pass | 95% pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | 10 | 10 | 10 | 10 |
| 1 | 10 | 10 | 10 | 10 | 20 |
| 2 | 10 | 10 | 10 | 40 | 125 |
| 3 | 20 | 100 | 175 | 450 | >1,000 |
| 4 | 250 | 800 | >1,000 | >1,000 | >1,000 |
| 5 | 600 | >1,000 | >1,000 | >1,000 | >1,000 |
| 6+ | >1,000 | >1,000 | >1,000 | >1,000 | >1,000 |

This table makes the policy trade-off explicit. A 50% target permits the rule
to fail for half the ligands. At 90–95%, the tail controls the result and most
flexible groups remain unresolved. The selected 75% target is a transparent
middle operating point. It is not claimed to be the uniquely correct target. A
more conservative 80% policy would use 175 for three bonds and would leave four
bonds unresolved by 1,000.

---

## 6. How the exact counts were merged into production tiers

The ranges were created only after the exact-count calculation:

1. Counts 0, 1, and 2 were merged because all three passed at 10 attempts.
2. Count 3 remained separate because its budget increased to 100.
3. Count 4 remained separate because its budget increased again to 800.
4. Counts 5 and above were grouped as an unresolved high-flexibility tail. They
   were not merged because they showed identical behavior; they were merged
   because none established a finite stopping budget within the available pool.

The complete grouped result is:

| Strict rotatable bonds | Ligands | Exact-count evidence | Tier budget | Median new states in next 100 | 75th percentile | Ligands with ≤5 new states | Interpretation |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 0–2 | 343 | 0: 10; 1: 10; 2: 10 | 10 | 1 | 2 | 299/343 | Criterion met |
| 3 | 180 | 3: 100 | 100 | 2 | 5.25 | 135/180 | Direct 75% criterion met |
| 4 | 148 | 4: 800 | 800 | 2 | 5 | 114/148 | Criterion met |
| 5+ | 373 | 5–17: >1,000 | 1,000 | 12 | 27 | 118/373 | Cap; not saturated |

The last row is qualitatively different from the first three. Its 75th
percentile is 27 new states per next 100 attempts, well above the cutoff of 5.
The 1,000 value is therefore a practical maximum, not a saturation estimate.

---

## 7. Generation-cost impact

| Policy | Total attempts | Attempts avoided | Reduction |
| :--- | ---: | ---: | ---: |
| 1,000 for every ligand | 1,044,000 | 0 | 0% |
| Updated 0.75 Å direct-75%-coverage rule | 512,830 | 531,170 | 50.88% |

The 0.75 Å rule reduces generation by approximately half while preserving a
fine definition of geometric difference. The savings come primarily from
avoiding redundant generation for rigid ligands; the unresolved 5+ group
remains at the full cap. The original interpolated-percentile implementation
required 521,830 attempts, so replacing it with direct 75% coverage saves an
additional 9,000 attempts entirely through the three-bond change from 150 to
100.

---

## 8. Recommended internal-meeting narrative

The result can be presented in five steps:

### Step 1: State the practical problem

> We already selected the 75:25 generator mixture. Now we need to decide how
> many conformers to generate for each ligand. Using 1,000 for everything is
> simple, but it is clearly wasteful for rigid molecules.

### Step 2: Define what “enough” means

> After generating K attempts, we examine the next 100. If those 100 attempts
> produce almost no new geometric states, continued generation has low marginal
> value. We stop when at least 75% of ligands in that exact bond-count group add
> no more than five new states, and we require that result to persist at larger
> tested budgets.

### Step 3: Show exact bond counts before ranges

> We did not assume the bond ranges in advance. At 0.75 Å, exact counts zero,
> one, and two all pass at 10; count three passes at 100; count four passes at
> 800; and counts five and above do not pass by 1,000.

### Step 4: Derive the tiers transparently

> Because zero through two behave the same, they can be merged. Three and four
> remain separate because their budgets are clearly different. Five and above
> remain at the 1,000 cap because the data do not demonstrate saturation.

### Step 5: End with the practical impact

> This adaptive rule cuts the generation workload by 50.88% for the CASF
> composition, without pretending that highly flexible ligands are saturated.

---

## 9. Interpretation and limitations

This experiment supports a practical, generator-specific rule of thumb. It does
not prove complete sampling of physical conformational space.

The main limitations are:

- Results are conditional on the selected Qwen and LoQI generators and their
  75:25 allocation.
- Geometric states are defined using greedy, symmetry-aware heavy-atom RMSD
  clustering and therefore depend on stream order.
- The current calculation uses one deterministic stream order. A stronger
  manuscript analysis should add order replicates or bootstrap uncertainty.
- Five new states, 100 future attempts, and 75% ligand coverage are transparent
  operating choices rather than uniquely data-determined constants. Their
  sensitivity is reported explicitly.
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
- Do not present 75% ligand coverage as uniquely correct; show the 50–95%
  sensitivity and state the efficiency-versus-coverage trade-off.

---

## 10. Final conclusion

The experiment supports an adaptive conformer-generation policy rather than a
universal count. Rigid ligands rapidly exhaust the geometries accessible to the
selected generators, whereas flexible ligands continue to produce new states at
much larger budgets.

At a 0.75 Å definition of a distinct geometric state, the data support budgets
of **10, 100, and 800 attempts** for ligands with **0–2, 3, and 4 strict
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
- Complete follow-up sensitivity report:
  `../casf_geometric_saturation_parameter_sensitivity_v1/REPORT.md`
- Window and novelty-cutoff sensitivity:
  `../casf_geometric_saturation_parameter_sensitivity_v1/tables/parameter_sensitivity_rules.csv`
- Direct ligand-coverage sensitivity:
  `../casf_geometric_saturation_parameter_sensitivity_v1/tables/coverage_sensitivity_rules.csv`
- Parameter-sensitivity analysis script:
  `../../../scripts/analyze_casf_saturation_parameter_sensitivity.py`
- Coverage-sensitivity analysis script:
  `../../../scripts/analyze_casf_saturation_coverage_sensitivity.py`
