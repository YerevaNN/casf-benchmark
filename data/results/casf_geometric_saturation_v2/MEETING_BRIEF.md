# Internal meeting brief: 90:10 conformer-generation tiers

## The recommendation

Use **90% Qwen + 10% LoQI**, then allocate total generation attempts by strict
rotatable-bond count:

| Strict rotatable bonds | Attempts | Source allocation | Status |
| ---: | ---: | :--- | :--- |
| 0–2 | 10 | 9 Qwen + 1 LoQI | Stopping rule met |
| 3 | 125 | approximately 112–113 Qwen + 12–13 LoQI | Stopping rule met |
| 4 | 900 | 810 Qwen + 90 LoQI | Stopping rule met |
| 5+ | 1,000 | 900 Qwen + 100 LoQI | Cap; not shown to be saturated |

This requires **532,130 attempts** across the 1,044 CASF ligands, **49.03% fewer**
than generating 1,000 for every ligand.

## What was measured

A conformer is one **new geometric state** when its symmetry-aware heavy-atom
RMSD is at least 0.75 Å from every earlier accepted state for that ligand.

After a candidate budget `K`, we count the new states in the next 100 attempts.
The budget passes when at least 75% of ligands in that exact bond-count class
add no more than five new states, and the same remains true at all larger tested
budgets.

The 75% requirement is an operating choice, not a discovered physical
constant. At 90% population coverage, the three-bond recommendation increases
from 125 to 600 and the four-bond group does not pass by 1,000.

## The source comparison

Use
[`source_policy_stopping_budgets.png`](../casf_geometric_saturation_source_policies_v1/figures/source_policy_stopping_budgets.png)
for the first result slide.

| Exact bonds | Qwen only | LoQI only | 90:10 mix |
| ---: | ---: | ---: | ---: |
| 0 | 10 | 10 | 10 |
| 1 | 10 | 10 | 10 |
| 2 | 10 | 10 | 10 |
| 3 | 150 | 10 | 125 |
| 4 | >900 | 50 | 900 |
| 5 | >900 | 150 | >1,000 |
| 6 | >900 | 450 | >1,000 |
| 7 | >900 | 800 | >1,000 |
| 8+ | >900 | >900 | >1,000 |

## The interpretation that prevents the wrong conclusion

LoQI reaches the cutoff early because it produces fewer distinct states. At a
common 900-attempt budget, the 90:10 mixture retains a median **99.08%** of the
Qwen-only state count, while LoQI alone retains **37.45%**.

Use
[`source_policy_state_yield_at_900.png`](../casf_geometric_saturation_source_policies_v1/figures/source_policy_state_yield_at_900.png)
to show this. The Qwen and 90:10 curves nearly overlap; the LoQI curve is much
lower for flexible ligands.

The sentence to use is:

> LoQI's lower stopping budgets reflect lower ongoing novelty together with a
> lower total geometric-state yield. The 90:10 mixture preserves almost all of
> Qwen's state yield at the same total budget while retaining a LoQI component.

Do not claim that LoQI covers the space better, that the complete physical
space is saturated, or that 1,000 is sufficient for the five-plus group.

The complete narrative and tables are in
[`INTERNAL_MEETING_REPORT.md`](INTERNAL_MEETING_REPORT.md).
