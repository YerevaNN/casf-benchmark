# Internal meeting: deriving conformer-generation tiers

## Slide 1 — What number are we trying to choose?

Use `figures/meeting_00_budget_method.png`.

Suggested talk track:

> We already selected the 75:25 Qwen–LoQI mixture. The remaining question is how
> many conformers to generate for each ligand. After generating K attempts, I
> look at the next 100 attempts and ask how many genuinely new geometries they
> add. At 0.75 Å, a structure is new only if it is at least 0.75 Å from every
> earlier geometric representative.

> I call a budget sufficient when the 75th percentile is at most five new states
> per next 100 attempts. In plain language, for at least 75% of ligands in that
> exact bond-count class, another 100 attempts add no more than five new states.
> I also require the result to stay at or below five at every larger tested
> budget, so one unusually quiet 100-attempt block does not determine the rule.

Why these choices:

- Five new states per 100 attempts is a transparent 5% marginal-novelty cutoff.
- The 75th percentile is more conservative than using the median ligand.
- The 0.75 Å value is the central resolution; 0.50 and 1.00 Å are sensitivity
  analyses rather than hidden tuning.

## Slide 2 — Show the exact bond-count evidence

Use `figures/meeting_02_0p75_budget_derivation.png`.

Suggested talk track:

> I did not begin by choosing ranges such as 0–3 or 4–6. Every strict
> rotatable-bond count was analyzed separately. Green means the next 100
> attempts add few new states, and red means substantial novelty remains. The
> white circles mark the first tested budget that passes the cutoff and remains
> below it. A cross means the cutoff was not reached by 1,000 attempts.

Read the central result directly from the plot:

- 0 rotatable bonds: 10 attempts.
- 1 rotatable bond: 10 attempts.
- 2 rotatable bonds: 10 attempts.
- 3 rotatable bonds: 150 attempts.
- 4 rotatable bonds: 800 attempts.
- 5 or more rotatable bonds: the criterion was not reached by 1,000.

The important transition is not a fitted curve. It is visible in the exact
rows: the required budget rises sharply between two, three, four, and five
rotatable bonds.

## Slide 3 — Show that the result depends on geometric resolution

Use `figures/meeting_01_exact_stopping_budgets.png`.

Suggested talk track:

> This is the same calculation at all three RMSD thresholds. At 0.50 Å, small
> coordinate changes count as new states, so flexible molecules continue to
> produce novelty. At 1.00 Å, more structures are treated as the same state and
> the stopping budgets become much smaller. The 0.75 Å column is the middle
> operating point, not the only result.

Key sensitivity result:

| Exact rotatable bonds | 0.50 Å | 0.75 Å | 1.00 Å |
| ---: | ---: | ---: | ---: |
| 0 | 10 | 10 | 10 |
| 1 | 10 | 10 | 10 |
| 2 | 125 | 10 | 10 |
| 3 | >1,000 | 150 | 20 |
| 4 | >1,000 | 800 | 175 |
| 5 | >1,000 | >1,000 | 500 |
| 6 | >1,000 | >1,000 | 700 |
| 7+ | >1,000 | >1,000 | >1,000 |

`>1,000` means "not demonstrated within the available pool," not "the correct
budget is exactly 1,000."

## Slide 4 — Explain how exact counts became tiers

Use `figures/meeting_03_0p75_tier_table.png`.

Suggested talk track:

> Only after calculating every exact count did I merge adjacent cases. Counts
> zero, one, and two all passed at 10, so they form one tier. Counts three and
> four have clearly different budgets and remain separate. Counts five and
> above are grouped as an unresolved high-flexibility tail because none reached
> the criterion—not because they have identical conformational behavior.

The proposed 0.75 Å operational rule is therefore:

| Strict rotatable bonds | Budget | Meaning |
| ---: | ---: | :--- |
| 0–2 | 10 | Stopping criterion met |
| 3 | 150 | Stopping criterion met |
| 4 | 800 | Stopping criterion met |
| 5+ | 1,000 | Generation cap; saturation not demonstrated |

## Slide 5 — Finish with the practical impact

Use `figures/meeting_04_workload_comparison.png`.

Suggested talk track:

> Generating 1,000 structures for all 1,044 CASF ligands requires 1,044,000
> attempts. The 0.75 Å rule requires 521,830 attempts, a reduction of 522,170,
> or 50.02%. This reduction comes primarily from avoiding obviously redundant
> generation for rigid ligands. The difficult 5+ rotatable-bond group remains at
> the 1,000-attempt cap.

## The conclusion to state

> The result supports an adaptive conformer budget. Rigid ligands saturate the
> generator-accessible geometric space quickly, whereas flexible ligands keep
> producing new geometries at much larger budgets. At a 0.75 Å definition of a
> distinct state, the data support budgets of 10, 150, and 800 for ligands with
> 0–2, 3, and 4 rotatable bonds, respectively. For ligands with five or more
> rotatable bonds, 1,000 should be presented as a computational cap rather than
> evidence of complete saturation.

## What not to claim

- Do not say that the complete physical conformational space was covered.
- Do not say that 1,000 is sufficient for the 5+ group.
- Do not describe the bond ranges as predefined.
- Do not present 0.75 Å as uniquely correct; present 0.50 and 1.00 Å as the
  resolution sensitivity.
- The current result uses one deterministic stream order. A stronger manuscript
  claim should add order replicates or bootstrap uncertainty.
