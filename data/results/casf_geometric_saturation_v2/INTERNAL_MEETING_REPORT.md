# Choosing conformer-generation budgets for a 90:10 Qwen–LoQI mixture

## Internal analysis report

### The decision

The production mixture is **90% Qwen and 10% LoQI**. This choice incorporates
the separate generation-time result while keeping LoQI represented in the
ensemble. The timing measurements themselves are not recalculated in this
report; this report asks the next question: once the 90:10 mixture is chosen,
how many total conformers should be attempted for ligands of different
flexibilities?

The central operational rule is:

> At a 0.75 Å definition of a distinct geometric state, select the smallest
> tested budget for which at least 75% of ligands add no more than five new
> states in the next 100 generation attempts, and require that at least 75%
> continue to pass at every larger tested budget.

Applied independently to every exact strict rotatable-bond count, this gives
the following production tiers for the 90:10 mixture:

| Strict rotatable bonds | Total attempts | Approximate source allocation | What the result means |
| ---: | ---: | :--- | :--- |
| 0–2 | 10 | 9 Qwen + 1 LoQI | The rule already passes at the smallest tested budget |
| 3 | 125 | 112–113 Qwen + 12–13 LoQI | The rule first passes and remains passed |
| 4 | 900 | 810 Qwen + 90 LoQI | The rule first passes and remains passed |
| 5+ | 1,000 | 900 Qwen + 100 LoQI | Production cap; saturation was not demonstrated |

The 125-attempt tier cannot have an exactly integer 90:10 split. The analyzed
stream was exact in blocks of ten, with the source order shuffled within each
block, so a 125-attempt prefix contains either 112 Qwen and 13 LoQI attempts or
113 Qwen and 12 LoQI attempts.

Across the 1,044 CASF ligands, these tiers require **532,130 total generation
attempts** rather than 1,044,000. That is **511,870 fewer attempts, a 49.03%
reduction**. The saving comes from rigid ligands; all ligands with five or more
rotatable bonds remain at the 1,000-attempt cap.

---

## 1. What “a new state” means

This analysis is not a recovery calculation. Recovery asks whether at least
one generated structure is close to the known experimental conformer. Here we
instead ask whether continued generation is still adding geometries that were
not already present in the generated ensemble.

For one ligand, conformers are processed in generation order:

1. The first valid conformer becomes the first geometric state.
2. Each later valid conformer is aligned to every previously accepted state
   using symmetry-aware heavy-atom RMSD.
3. If it is less than 0.75 Å from any accepted state, it is counted as a
   geometric repeat.
4. If it is at least 0.75 Å from every accepted state, it is one new state and
   becomes a representative for later comparisons.

For example, suppose a ligand has accumulated 73 states after 500 attempts. If
the next 100 attempts contain five conformers that are at least 0.75 Å from all
states accepted before them, the state count grows from 73 to 78. Its marginal
novelty at budget 500 is therefore five new states per next 100 attempts.

This is a reproducible proxy for saturation of the **generator-accessible
geometric space**. It does not prove that all physically possible or
thermodynamically accessible conformations have been found, and a state is not
being claimed as a distinct energy basin.

PoseBusters-rejected or invalid source records remain empty attempted slots.
The analysis therefore measures useful geometric novelty per generation
attempt, rather than duplicate rate only among successful conformers.

---

## 2. Why Qwen, LoQI, and the mixture were calculated separately

The same 1,044 selected CASF ligands were analyzed under three generation
policies:

- **Qwen only**
- **LoQI only**
- **90% Qwen + 10% LoQI**

This separation matters because “reaches saturation earlier” can have two very
different explanations. A generator may efficiently cover the relevant space,
or it may simply generate fewer distinct states. The stopping budget alone
cannot distinguish these explanations, so the report shows both marginal
novelty and the total number of accepted states.

For Qwen-only and LoQI-only, a budget of 900 is the largest testable point: the
calculation needs source attempts 901–1,000 as the next-100 look-ahead block.
The 90:10 stream can be tested at budget 1,000 because its 1,100 attempted
slots, including look-ahead, require 990 Qwen and 110 LoQI source attempts.

The tested budgets were:

`10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1,000`.

The same fixed seed (`20261125`), source pools, attempted-slot construction,
and state definition were used for all three policies.

---

## 3. The three-way result

![Stopping budgets for Qwen, LoQI, and the 90:10 mixture](../casf_geometric_saturation_source_policies_v1/figures/source_policy_stopping_budgets.png)

**Figure 1. Smallest tested sustained stopping budget at 0.75 Å.** Gray cells
did not satisfy the direct 75% coverage rule within the available test range.
`>900` and `>1,000` mean “not demonstrated by that budget,” not that the next
integer budget would necessarily pass.

| Exact strict rotatable bonds | Ligands | Qwen only | LoQI only | 90% Qwen + 10% LoQI |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 55 | 10 | 10 | 10 |
| 1 | 111 | 10 | 10 | 10 |
| 2 | 177 | 10 | 10 | 10 |
| 3 | 180 | 150 | 10 | 125 |
| 4 | 148 | >900 | 50 | 900 |
| 5 | 131 | >900 | 150 | >1,000 |
| 6 | 101 | >900 | 450 | >1,000 |
| 7 | 54 | >900 | 800 | >1,000 |
| 8 | 41 | >900 | >900 | >1,000 |
| 9 | 16 | >900 | >900 | >1,000 |
| 10 | 11 | >900 | >900 | >1,000 |
| 11 | 8 | >900 | >900 | >1,000 |
| 12 | 5 | >900 | >900 | >1,000 |
| 13 | 4 | >900 | >900 | >1,000 |
| 14 | 1 | >900 | >900 | >1,000 |
| 17 | 1 | >900 | >900 | >1,000 |

The exact-count results were calculated before the ranges were formed. Counts
0, 1, and 2 were merged only because all three return the same 10-attempt
result. Count 3 and count 4 remain separate because they require 125 and 900
attempts. Counts 5 and above are grouped only as an unresolved high-flexibility
tail at the common production cap.

![Fraction of ligands passing across tested budgets](../casf_geometric_saturation_source_policies_v1/figures/source_policy_passing_curves.png)

**Figure 2. Fraction of ligands adding no more than five states in the next 100
attempts.** The dashed line is the 75% population requirement. The central
budget is the first tested point that is at or above the line and stays at or
above it at every later tested point.

---

## 4. Why LoQI’s smaller stopping budgets do not mean better coverage

LoQI reaches the marginal-novelty cutoff much earlier than Qwen. If the only
quantity shown were the stopping budget, this could be misread as LoQI covering
the space more efficiently. The state counts show that the main reason is that
LoQI generates a substantially smaller set of distinct geometries.

![Accepted geometric states at a common budget of 900](../casf_geometric_saturation_source_policies_v1/figures/source_policy_state_yield_at_900.png)

**Figure 3. Median number of accepted geometric states after 900 total
attempts.** Qwen and the 90:10 mixture are nearly overlapping. LoQI has far
fewer states for flexible ligands, which explains why its marginal novelty
drops below the stopping cutoff earlier.

| Exact bonds | Ligands | Qwen median states | LoQI median states | 90:10 median states |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 55 | 1 | 1 | 1 |
| 1 | 111 | 2 | 2 | 2 |
| 2 | 177 | 6 | 3 | 6 |
| 3 | 180 | 20.5 | 7 | 20 |
| 4 | 148 | 66 | 15 | 63.5 |
| 5 | 131 | 115 | 23 | 116 |
| 6 | 101 | 226 | 45 | 214 |
| 7 | 54 | 278.5 | 70.5 | 269.5 |
| 8 | 41 | 442 | 94 | 408 |
| 9 | 16 | 627 | 168 | 625.5 |

Across all 1,044 ligands at the common 900-attempt budget:

- the 90:10 mixture retains a median **99.08%** of the Qwen-only state count;
- the middle 50% of mix-to-Qwen ratios is **95.24% to 100.00%**;
- the mixture has more states than Qwen for 184 ligands, the same number for
  319, and fewer for 541;
- LoQI retains a median **37.45%** of the Qwen-only state count.

Therefore, LoQI’s early stopping values should be described as **lower ongoing
novelty together with lower total diversity**, not as proof of superior space
coverage. Conversely, the 90:10 mixture preserves almost all of the Qwen state
yield at the same total attempt budget while including a LoQI contribution.

This analysis does not by itself prove that LoQI contributes complementary
states: the mixture has slightly fewer states than Qwen for more ligands than
it has more. Its justification is the combined decision across generation
time, recovery/diversity evidence elsewhere in the benchmark, and the present
finding that a 10% LoQI allocation does not materially collapse state yield.

---

## 5. Why 75% is a policy choice, and what changes if it is moved

The 75% population requirement is not discovered by an optimization procedure.
It is an explicit operating choice: stronger than a median-ligand rule, but
less tail-dominated than requiring 90% or 95% of ligands to pass. The result was
therefore recalculated at 50%, 75%, 80%, 90%, and 95% direct ligand coverage.

For the chosen 90:10 mixture:

| Exact bonds | 50% pass | 75% pass | 80% pass | 90% pass | 95% pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | 10 | 10 | 10 | 10 |
| 1 | 10 | 10 | 10 | 10 | 30 |
| 2 | 10 | 10 | 20 | 40 | 125 |
| 3 | 30 | 125 | 200 | 600 | 1,000 |
| 4 | 250 | 900 | >1,000 | >1,000 | >1,000 |
| 5 | 900 | >1,000 | >1,000 | >1,000 | >1,000 |
| 6+ | >1,000 | >1,000 | >1,000 | >1,000 | >1,000 |

The practical conclusion is not that 75% is uniquely correct. It is that the
rigid 0–2 group is stable across reasonable choices, while the recommendations
for three and four rotatable bonds depend strongly on how much of the ligand
population must satisfy the rule. A 90% target would raise the three-bond tier
from 125 to 600 and would leave four bonds unresolved.

The complete exact-count values for all three source policies and all five
population targets are stored in
[`source_policy_coverage_rules.csv`](../casf_geometric_saturation_source_policies_v1/tables/source_policy_coverage_rules.csv).

---

## 6. Production cost under the same central rule

For unresolved groups, the workload calculation uses the 1,000-attempt
production cap. This is a production accounting convention, not evidence that
the group saturates at 1,000.

| Policy | Total attempts across 1,044 ligands | Reduction from 1,044,000 |
| :--- | ---: | ---: |
| Qwen only | 551,430 | 47.18% |
| LoQI only | 207,930 | 80.08% |
| 90% Qwen + 10% LoQI | 532,130 | 49.03% |

The LoQI-only workload is smallest because its geometric-state yield is also
smallest. It should not be selected from this table alone. For the selected
90:10 mixture, the adaptive tiers nearly halve total attempted generation while
retaining the 1,000 cap for every ligand class in which ongoing novelty remains
substantial.

---

## 7. Recommended statement for the paper

> To determine a practical conformer-generation budget, we measured marginal
> geometric novelty in 1,044 CASF reference ligands. A generated conformer was
> counted as a new state when its symmetry-aware heavy-atom RMSD was at least
> 0.75 Å from every previously accepted state. For each exact strict
> rotatable-bond count, we selected the smallest tested budget at which at
> least 75% of ligands added no more than five new states in the next 100
> attempts, provided this criterion remained satisfied at all larger tested
> budgets. For a 90% Qwen and 10% LoQI generation mixture, the resulting
> budgets were 10 attempts for ligands with zero to two rotatable bonds, 125
> for three bonds, and 900 for four bonds. Ligands with five or more rotatable
> bonds did not satisfy the stopping criterion within 1,000 attempts and were
> therefore retained at a 1,000-attempt computational cap. These adaptive
> budgets reduce the total attempted generation on the CASF composition by
> 49.03% relative to making 1,000 generation attempts for every ligand. At a
> common budget of 900 attempts, the mixed policy retained a median 99.08% of the
> Qwen-only geometric-state count, whereas LoQI alone retained 37.45%, showing
> that early marginal saturation must be interpreted together with total
> state yield.

---

## 8. Claims this experiment supports—and does not support

The experiment supports these statements:

- a fixed 1,000-attempt budget is strongly redundant for rigid CASF ligands;
- the generation budget should increase sharply with rotatable-bond count;
- a 90:10 Qwen–LoQI mixture retains nearly the Qwen-only geometric-state yield
  at a common total attempt budget;
- the proposed adaptive rule cuts attempted generation by about half on this
  CASF cohort.

It does **not** establish that:

- all physically possible conformational space has been covered;
- 1,000 attempts are sufficient for ligands with five or more rotatable bonds;
- LoQI’s smaller stopping budgets mean that LoQI covers more space;
- 0.75 Å, five new states, a 100-attempt look-ahead, or 75% ligand coverage is
  a universal physical constant;
- the same tiers will transfer unchanged to a dataset with a substantially
  different ligand-size or flexibility distribution.

Counts above nine rotatable bonds are sparse, and the greedy online state count
depends on stream order. The present run uses one declared deterministic seed.
Order replicates or bootstrap uncertainty would be appropriate before turning
the high-flexibility tail into a stronger manuscript claim.

---

## Reproducibility files

- Analysis script:
  [`scripts/analyze_casf_saturation_source_policies.py`](../../../scripts/analyze_casf_saturation_source_policies.py)
- Per-ligand results:
  [`per_ligand_source_policy.csv`](../casf_geometric_saturation_source_policies_v1/tables/per_ligand_source_policy.csv)
- Full policy-by-budget summaries:
  [`source_policy_summary.csv`](../casf_geometric_saturation_source_policies_v1/tables/source_policy_summary.csv)
- All direct-coverage rules:
  [`source_policy_coverage_rules.csv`](../casf_geometric_saturation_source_policies_v1/tables/source_policy_coverage_rules.csv)
- State-yield comparison at 900:
  [`source_policy_state_yield_at_900.csv`](../casf_geometric_saturation_source_policies_v1/tables/source_policy_state_yield_at_900.csv)
- Mix-to-Qwen and LoQI-to-Qwen retention:
  [`source_policy_retention_at_900.csv`](../casf_geometric_saturation_source_policies_v1/tables/source_policy_retention_at_900.csv)
- Workload calculation:
  [`source_policy_workload.csv`](../casf_geometric_saturation_source_policies_v1/tables/source_policy_workload.csv)
- Run metadata:
  [`metadata.json`](../casf_geometric_saturation_source_policies_v1/metadata.json)
