# Ligand-only conformer-budget heuristic v1

## Conclusion

The selected operational rule is:

```text
if RDKit_strict_rotatable_bonds <= 3:
    cached_candidate_budget = 100
else:
    cached_candidate_budget = 1000
```

This is a cached-candidate budget, not a valid-conformer target and not a hardware limit. Invalid, identity-failing, PoseBusters-failing, missing-coordinate, and absent-pool slots remain in the denominator as non-hits. The 1,000-candidate ceiling is the available reference policy.

On all 1,044 frozen CASF ligands, the rule uses a mean of 549.1 candidates (45.1% fewer than uniform 1,000). Expected 0.75 Å single-reference recovery is 90.13% versus 90.70% at uniform 1,000, a paired loss of 0.57 percentage points. The one-sided 95% ligand-bootstrap upper bound is 0.83 points, so the prespecified 1.0-point noninferiority requirement is met.

## Frozen cohort and sources

| item | value |
| --- | --- |
| Original CASF reference entries | 1236 |
| Frozen selected unique ligands | 1044 |
| Multi-crystal compounds | 114 |
| Entries in multi-crystal compounds | 306 |
| Excluded by frozen deduplication | 192 |
| Ligands with Qwen pool | 1031 |
| Ligands missing Qwen pool | 13 |
| Ligands with LoQI pool | 1025 |
| Ligands missing LoQI pool | 19 |
| Ligands with both pools | 1025 |
| Qwen valid conformers | 990116 |
| LoQI valid conformers | 1019391 |
| Qwen cached candidate slots | 1044000 |
| LoQI cached candidate slots | 1044000 |
| Qwen generation manifests available | 1044 |
| LoQI generation manifests available | 1044 |
| Qwen generated candidates recorded by manifests | 1043780 |
| LoQI generated candidates recorded by manifests | 1044000 |
| Qwen PoseBusters inputs recorded by manifests | 1043780 |
| LoQI PoseBusters inputs recorded by manifests | 1044000 |
| Qwen PoseBusters passes recorded by manifests | 990116 |
| LoQI PoseBusters passes recorded by manifests | 1019391 |
| Rotatable-bond distribution | {"0": 55, "1": 111, "2": 177, "3": 180, "4": 148, "5": 131, "6": 101, "7": 54, "8": 41, "9": 16, "10": 11, "11": 8, "12": 5, "13": 4, "14": 1, "17": 1} |

The CASF cohort has broad chemical coverage but exactly one deterministically selected crystal target per ligand. It measures preservation of **single-reference recovery**, not complete conformational coverage. The selection did not inspect generator outputs or RMSDs.

The production sources are `qwen_1p7b_fsq_bigdata_step47023_fixed` and `loqi_raw_fixed`. The paper/configuration freezes the production sources but not a unique cross-source allocation; 50:50 is the primary continuity analysis and 75:25 is sensitivity only. Selection reason: two- and three-tier mean budgets were effectively tied; the simpler rule was preferred. Candidate allocation is treated as a fixed input: 50:50 is the continuity analysis and 75:25 is sensitivity, not an allocation-selection experiment.

## Policy comparison

| policy | mean_budget | recovery | loss | loss_upper_one_sided_95 | noninferior_1pp |
| --- | --- | --- | --- | --- | --- |
| dynamic formula | 66.4 | 0.7880 | 0.1190 | 0.1298 | False |
| uniform 100 | 100.0 | 0.8061 | 0.1009 | 0.1120 | False |
| oracle (unattainable) | 160.1 | 0.9001 | 0.0069 | 0.0071 | True |
| uniform 250 | 250.0 | 0.8538 | 0.0533 | 0.0604 | False |
| prespecified 100/500/1000 | 257.3 | 0.8695 | 0.0375 | 0.0434 | False |
| uniform 500 | 500.0 | 0.8824 | 0.0246 | 0.0284 | False |
| continuous three-tier fit | 542.5 | 0.9017 | 0.0054 | 0.0075 | True |
| continuous two-tier fit | 549.1 | 0.9013 | 0.0057 | 0.0083 | True |
| selected rule | 549.1 | 0.9013 | 0.0057 | 0.0083 | True |
| uniform 750 | 750.0 | 0.8972 | 0.0098 | 0.0114 | False |
| uniform 1000 | 1000.0 | 0.9070 | 0.0000 | 0.0000 | True |

The continuous optimization found lower raw integer budgets before operational rounding. The selected low-flexibility budget was rounded upward to a convenient value divisible under both 50:50 and 75:25 allocation. The prespecified 100/500/1,000 rule is retained only as an intuitive comparator; it does not meet the primary noninferiority bound.

## Scaffold cross-validation and stability

| policy_class | mean_budget | recovery | reference_recovery | loss | loss_upper_one_sided_95 |
| --- | --- | --- | --- | --- | --- |
| two_tier | 560.3 | 0.9009 | 0.9070 | 0.0061 | 0.0086 |
| three_tier | 521.7 | 0.8984 | 0.9070 | 0.0087 | 0.0116 |

Five-fold Bemis-Murcko splitting kept each scaffold in one fold. The three-tier fit had less stable held-out loss, so the simpler two-tier rule was retained. Across 200 ligand-bootstrap refits, two-tier cutpoint counts were `{3: 157, 4: 43}`; the low-tier budget 5th/50th/95th percentiles were 100/100/300 candidates after upward rounding.

## External multi-reference transfer check

| panel | family | panel_ligands | eligible_molecules | mean_budget | selected_coverage | uniform_1000_coverage | loss | loss_upper_one_sided_95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLINDER22 | individual_ligand | 22 | 22 | 672.7 | 0.9771 | 0.9839 | 0.0068 | 0.0138 |
| PLINDER22 | shared_ligand | 22 | 20 | 672.7 | 0.9954 | 0.9959 | 0.0005 | 0.0013 |
| PLINDER22 | shared_protein | 22 | 14 | 672.7 | 0.9906 | 0.9912 | 0.0006 | 0.0013 |
| ATC48 | individual_ligand | 48 | 47 | 700.0 | 0.9734 | 0.9779 | 0.0045 | 0.0096 |
| ATC48 | shared_ligand | 48 | 27 | 700.0 | 0.9851 | 0.9852 | 0.0000 | 0.0000 |
| ATC48 | shared_protein | 48 | 23 | 700.0 | 0.9920 | 0.9920 | 0.0000 | 0.0000 |

| panel | metric | selected | uniform_1000 | molecules |
| --- | --- | --- | --- | --- |
| PLINDER22 | valid_yield | 0.9053 | 0.9053 | 22 |
| PLINDER22 | effective_clusters_0p5 | 130.0350 | 131.7576 | 22 |
| ATC48 | valid_yield | 0.8984 | 0.8984 | 48 |
| ATC48 | effective_clusters_0p5 | 132.0550 | 134.6372 | 48 |

The cleaned PLINDER22 panel contains 1,067 retained experimental reference representatives across 22 ligand identities; the retained pharmacophore tables evaluate representative query constructions rather than treating those structures as independent observations. ATC48 is a second 48-ligand panel. The rule is assigned to every panel ligand without retuning. `eligible_molecules` is lower only when an endpoint lacks a qualifying query (47 of 48 ATC48 ligands for the individual-ligand 4/4 endpoint). Individual-ligand pharmacophore coverage is primary; shared-ligand and protein-informed families are supporting. The primary individual-ligand losses are PLINDER22: 0.68 points (upper 1.38), ATC48: 0.45 points (upper 0.96). The 5/5 and 6/6 ligand-only rows are in `external_validation.csv` and show larger losses on PLINDER22.

This section is a **checkpoint-transfer sensitivity check**, not exact production-source validation. The retained PLINDER22 and ATC48 pharmacophore tables use Qwen v2 CoordToken step41054 plus their panel-specific LoQI pools, whereas the primary CASF analysis uses Qwen FSQ step47023 plus loqi_raw_fixed. No step47023 slot-level external pharmacophore cache is available. Existing exact adaptive-budget MAT-R/COV-R candidate-level inputs were not retained in a compatible slot-level form, so those endpoints were not reconstructed from summary tables.

## Sensitivity

| threshold_angstrom | allocation | recovery | reference_recovery | loss | loss_upper_one_sided_95 | passes_0p5pp | passes_1pp | passes_2pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | qwen | 0.7472 | 0.7711 | 0.0238 | 0.0295 | False | False | False |
| 0.5 | loqi | 0.7109 | 0.7375 | 0.0266 | 0.0331 | False | False | False |
| 0.5 | qwen50_loqi50 | 0.7728 | 0.7946 | 0.0219 | 0.0271 | False | False | False |
| 0.5 | qwen75_loqi25 | 0.7745 | 0.7947 | 0.0202 | 0.0251 | False | False | False |
| 0.75 | qwen | 0.8971 | 0.9071 | 0.0100 | 0.0143 | False | False | True |
| 0.75 | loqi | 0.8361 | 0.8487 | 0.0126 | 0.0170 | False | False | True |
| 0.75 | qwen50_loqi50 | 0.9013 | 0.9070 | 0.0057 | 0.0084 | False | True | True |
| 0.75 | qwen75_loqi25 | 0.9062 | 0.9125 | 0.0063 | 0.0094 | False | True | True |
| 1.0 | qwen | 0.9511 | 0.9569 | 0.0058 | 0.0093 | False | True | True |
| 1.0 | loqi | 0.8997 | 0.9071 | 0.0074 | 0.0110 | False | False | True |
| 1.0 | qwen50_loqi50 | 0.9525 | 0.9561 | 0.0036 | 0.0060 | False | True | True |
| 1.0 | qwen75_loqi25 | 0.9543 | 0.9582 | 0.0039 | 0.0065 | False | True | True |

The rule is **not stable across every prespecified sensitivity**. At 0.75 Å, both prespecified mixtures pass the 1-point criterion (2/2), but neither pure source does. At 0.5 Å, 0/4 allocations pass. No allocation/threshold combination passes the stricter 0.5-point margin.

## When uniform 1,000 remains preferable

Uniform 1,000 remains the conservative choice when 0.5 Å recovery, pure-source operation, or robust external multi-reference coverage is required. It also avoids relying on transfer evidence from a different Qwen checkpoint. The reduced rule is therefore recommended only for the prespecified 0.75 Å mixed-source operating point; the evidence does not justify treating it as a universal replacement for 1,000 candidates.

## Interpretation limits

- Rotatable bonds are an inexpensive flexibility proxy; ring motion, macrocycles, conjugation, and other complexity are not fully captured.
- CASF-ref-dedup supplies one selected crystal pose per ligand and cannot establish complete conformational coverage.
- PLINDER22 and ATC48 add multi-reference and pharmacophore checks but remain small panels, and their available Qwen cache is not the production CASF checkpoint.
- The rule is a practical allocation policy supported by these datasets, not a universal physical law.
- If the prespecified confidence bound is not met in a future cohort, uniform 1,000 is the correct default.

## Reproduction

Run `casf-analyze-conformer-budget-policy --config src/casf_benchmark/config/conformer_budget_policy.yaml`. The frozen configuration, exact input/output hashes, fold assignments, descriptors, spot checks, and run status are stored beside this report. No conformers were generated and no manuscript files were modified.
