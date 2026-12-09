# Generated conformer validation results currently available: Qwen and LoQI

**Report date:** 2026-12-09

**Run status:** Qwen full-campaign and LoQI ≥128-tail validation complete;
full budget-matched LoQI production generation complete on Firebird, with YSU
transfer of the <128-atom bulk in progress and common-profile validation pending

**Validation profile:** `generated_conformer_structural_validity_v1`

**Validation profile SHA-256:** `b330338cdff8a305f102b76cf5f9e0c3735f1f59d22d478ef5d41564136b3de5`

**Statistics profile:** `generated_conformer_statistics_v1`

**Statistics configuration SHA-256:** `7acb6a5a4354fe51cf4653f523bd5b2de443259b66ad7746fabd6882c6a092fa`

## Scope and interpretation

> **Correction (2026-12-09):** An earlier version of this report conflated the
> fixed-budget `chembl34-1k-x1k-firebird-v6-4gpu` benchmark with the final LoQI
> production campaign. The one-million-attempt benchmark contains 1,000
> molecules with 1,000 attempts each; it is not the requested Qwen-matched
> production dataset. The actual final LoQI production is the union of
> `loqi-qwen10-lt128-v1` and `loqi-qwen10-ge128-v1`. Firebird's independent
> verification receipts show that this union covers all 1,763,929 Qwen
> molecules with exactly one tenth of each Qwen budget: 127,221,015 successful
> LoQI conformers and zero generation failures. The numerical LoQI validation
> results below still cover only the 4,760-molecule ≥128-atom tail; the
> 1,759,169-molecule <128-atom bulk has not yet been run through the common
> PoseBusters profile.

This report records the completed structural-validation runs for:

- **Qwen v22:** the full ChEMBL34 generation campaign, containing 1,763,929 molecules.
- **LoQI:** the targeted ChEMBL34 subset containing 4,760 molecules with at least 128 total atoms.

The headline percentages are therefore **not an apples-to-apples model comparison**. The LoQI population is a small, unusually large-molecule subset, while the Qwen result is aggregated over the full campaign. The paired-comparison output contains zero eligible pairs because the two published releases do not represent the same evaluated population. A model-ranking claim requires a molecule-matched evaluation.

Generation success and structural validity are separate quantities throughout this report. Generation failures remain in the denominator of end-to-end valid yield.

## Final Firebird LoQI production status

The final LoQI production copied the Qwen campaign population and divided every
Qwen generation budget by ten:

| LoQI budget | Molecules | Generated conformers |
|---:|---:|---:|
| 1 | 243,885 | 243,885 |
| 10 | 218,893 | 2,188,930 |
| 80 | 266,345 | 21,307,600 |
| 100 | 1,034,806 | 103,480,600 |
| **Total** | **1,763,929** | **127,221,015** |

The `<128` component contains 1,759,169 molecules, 126,760,209 conformers and
7,042 shards; all 450 generation tasks and all 450 independent verification
tasks completed. The `≥128` complement contains 4,760 molecules, 460,806
conformers and 27 shards; all 15 generation and verification tasks completed.
The two molecule counts sum exactly to the 1,763,929-molecule Qwen campaign,
and the 127,221,015 LoQI attempts are exactly one tenth of Qwen's
1,272,210,150 attempts.

The `<128` component remains authoritative on Firebird in its original binary
shard format. Its YSU mirror is being populated by CPU Slurm transfer job
`429312`; it has not yet been run through the common 16-check PoseBusters
profile. Until that work publishes a checksummed release, the completed
numerical LoQI results in this report remain those of the ≥128-total-atom tail
only.

## What was checked

A conformer was counted as structurally valid only if every one of the following primary checks passed:

1. Coordinates are finite.
2. The generated molecule file loads.
3. The input/reference molecule loads.
4. The generated molecule sanitizes successfully.
5. The generated molecule can be converted to InChI.
6. All atoms are connected.
7. The molecule contains no radicals.
8. The molecular formula agrees with the input molecule.
9. The bond graph agrees with the input molecule.
10. Tetrahedral chirality agrees with the input molecule.
11. Double-bond stereochemistry agrees with the input molecule.
12. Bond lengths satisfy the distance-geometry bounds.
13. Bond angles satisfy the distance-geometry bounds.
14. There are no internal steric clashes.
15. Aromatic rings satisfy the planarity threshold.
16. Double bonds satisfy the planarity threshold.

The identity reference is the coordinate-free input molecule. Stereochemistry is inferred from the generated 3D structure. PoseBusters used InChI option `w`; a 0.25 relative tolerance for bond-length and bond-angle bounds; a 0.30 van der Waals clash threshold; and a 0.25 Å planarity threshold for aromatic rings and double bonds. Hydrogens were ignored in the geometry checks.

The statistics stage also measured:

- generation attempts, successes, failures, and success rate;
- valid conformer count, conditional validity among successful generations, and end-to-end valid yield among all attempts;
- molecules with at least one valid conformer and molecules with zero valid conformers;
- molecule-level means with 95% percentile bootstrap confidence intervals;
- each primary check independently, including pass, fail, missing/indeterminate counts, and pass rate;
- frozen strata by total atom count, heavy-atom count, rotatable-bond count, requested conformer budget, generation tier, generator, and generator-crossed strata.

Bootstrap intervals used 2,000 molecule-level resamples with seed `20261203`. Strata with fewer than 20 molecules are marked as lacking inferential support.

The run did **not** measure force-field energy, ensemble diversity or clustering, pairwise conformer RMSD coverage, or recovery of an experimental reference conformation. Those are separate analyses and should not be inferred from the structural-validity rate.

## Headline results

| Metric | Qwen v22, full campaign | LoQI, ≥128 total atoms |
|---|---:|---:|
| Molecules | 1,763,929 | 4,760 |
| Generation attempts | 1,272,210,150 | 460,806 |
| Successful generations | 1,260,709,741 | 460,806 |
| Failed generations | 11,500,409 | 0 |
| Generation success rate | 99.0960% | 100.0000% |
| Structurally valid conformers | 1,125,474,049 | 92,700 |
| Validity among successful generations | 89.2731% | 20.1169% |
| End-to-end valid yield among attempts | 88.4660% | 20.1169% |
| Molecules with at least one valid conformer | 1,738,251 | 4,256 |
| Molecules with zero valid conformers | 25,678 | 504 |
| Molecule coverage | 98.5443% | 89.4118% |
| Zero-valid molecule rate | 1.4557% | 10.5882% |
| Validator-error rows | 58 | 0 |

The composite validity count is an intersection of all 16 checks. Individual check failures overlap, so their failure counts must not be added together to explain the composite invalid count. The 58 Qwen validator-error rows were retained as indeterminate failures rather than silently dropped.

## Molecule-level statistics

These values give each molecule equal weight, unlike the pooled counts above, which give more weight to molecules with larger generation budgets.

| Statistic | Qwen mean (95% bootstrap CI) | LoQI mean (95% bootstrap CI) |
|---|---:|---:|
| Generation success fraction | 99.1244% (99.1151–99.1336%) | 100.0000% (100.0000–100.0000%) |
| Conditional structural-validity fraction | 89.6428% (89.6150–89.6714%) | 19.6388% (18.9831–20.3310%) |
| End-to-end valid-yield fraction | 88.9865% (88.9581–89.0148%) | 19.6388% (18.9546–20.3122%) |
| Molecule coverage | 98.5443% (98.5272–98.5626%) | 89.4118% (88.5714–90.2941%) |
| Zero-valid molecule rate | 1.4557% (1.4375–1.4723%) | 10.5882% (9.7269–11.4916%) |

## Individual primary checks

The eligible denominator is successful generations: 1,260,709,741 for Qwen and 460,806 for LoQI.

| Check | Qwen pass | Qwen fail | Qwen missing | Qwen pass rate | LoQI pass | LoQI fail | LoQI missing | LoQI pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coordinate finite | 1,260,709,741 | 0 | 0 | 100.0000% | 460,806 | 0 | 0 | 100.0000% |
| File loads | 1,260,709,683 | 0 | 58 | 100.0000% | 460,806 | 0 | 0 | 100.0000% |
| Reference loads | 1,260,709,683 | 0 | 58 | 100.0000% | 460,806 | 0 | 0 | 100.0000% |
| Sanitisation | 1,260,709,683 | 0 | 58 | 100.0000% | 460,806 | 0 | 0 | 100.0000% |
| InChI convertible | 1,260,620,688 | 88,995 | 58 | 99.9929% | 460,806 | 0 | 0 | 100.0000% |
| All atoms connected | 1,260,709,683 | 0 | 58 | 100.0000% | 460,806 | 0 | 0 | 100.0000% |
| No radicals | 1,260,709,683 | 0 | 58 | 100.0000% | 460,806 | 0 | 0 | 100.0000% |
| Molecular formula | 1,260,612,392 | 0 | 97,349 | 99.9923% | 460,806 | 0 | 0 | 100.0000% |
| Bonds | 1,260,612,392 | 0 | 97,349 | 99.9923% | 460,806 | 0 | 0 | 100.0000% |
| Tetrahedral chirality | 1,194,634,773 | 65,977,619 | 97,349 | 94.7589% | 107,057 | 353,749 | 0 | 23.2326% |
| Double-bond stereochemistry | 1,254,010,307 | 6,602,085 | 97,349 | 99.4686% | 445,394 | 15,412 | 0 | 96.6554% |
| Bond lengths | 1,244,249,975 | 16,459,708 | 58 | 98.6944% | 409,863 | 50,943 | 0 | 88.9448% |
| Bond angles | 1,249,286,083 | 11,423,600 | 58 | 99.0939% | 405,134 | 55,672 | 0 | 87.9186% |
| Internal steric clash | 1,196,592,654 | 64,117,029 | 58 | 94.9142% | 448,374 | 12,432 | 0 | 97.3021% |
| Planar aromatic rings | 1,260,489,844 | 219,839 | 58 | 99.9826% | 436,738 | 24,068 | 0 | 94.7770% |
| Planar double bonds | 1,259,221,983 | 1,487,700 | 58 | 99.8820% | 380,118 | 80,688 | 0 | 82.4898% |

LoQI's largest single-check loss is tetrahedral-chirality agreement, followed by double-bond planarity and the bond-angle/bond-length checks. This diagnosis applies to the ≥128-atom subset only. Qwen's largest single-check losses are tetrahedral-chirality agreement and internal steric clashes, but its rates are aggregated across the full campaign.

## LoQI subset composition

The LoQI result covers only the large-molecule campaign:

| Total atom count | Molecules |
|---|---:|
| Exactly 128 | 343 |
| 129–150 | 4,141 |
| 151–172 | 276 |

| Requested conformer budget | Molecules | Attempts |
|---:|---:|---:|
| 1 | 96 | 96 |
| 10 | 55 | 550 |
| 80 | 37 | 2,960 |
| 100 | 4,572 | 457,200 |
| **Total** | **4,760** | **460,806** |

## Output artifacts and storage

Both releases use the normalized `parquet_zarr_v1` storage contract so they can be joined later without changing the logical schema. The Qwen source data was validated in place and was not copied or reformatted; the LoQI output was normalized into the same contract.

### Qwen v22

- Release root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final/qwen_v22_paper_validation_release_v1`
- Validation root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final/qwen_v22_structural_validation_v1`
- Completed validation shards: 896/896
- Approximate release size: 21 GiB

### LoQI

- Release root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-ge128-v1/paper_dataset_v1`
- Validation root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-ge128-v1/structural_validation_v1`
- Completed validation shards: 27/27
- Approximate release size: 1.5 GiB

### Full LoQI budget-matched production

- Firebird `<128` source: `/mnt/fs2/casf-chembl34/experiments/loqi-qwen10-lt128-v1`
- Firebird `≥128` source: `/mnt/fs2/casf-chembl34/experiments/loqi-qwen10-ge128-v1`
- Firebird generation status: 1,763,929/1,763,929 molecules and 127,221,015/127,221,015 attempts independently verified
- YSU status: the `≥128` tail is present and validated; transfer of the 103 GiB `<128` bulk is in progress as job `429312`
- Whole-production common-profile validation: not yet complete

The separate `chembl34-1k-x1k-firebird-v6-4gpu` store is a fixed-budget
1,000-molecule benchmark, not part of the final budget-matched production
release. A mistakenly submitted validation of that benchmark was cancelled
before publication; it produced no release.

Each statistics release contains:

- `dataset_summary.json` — campaign-level and molecule-level headline statistics;
- `molecule_summary.parquet` — one row per molecule;
- `check_summary.parquet` — pass/fail/missing totals for every primary check;
- `stratum_summary.parquet` — the frozen size, flexibility, budget, tier, and generator strata;
- `paired_generator_summary.parquet` — paired-comparison output; empty here because there were no eligible matched pairs;
- `receipt.json` — configuration and software provenance;
- `checksums.sha256` — artifact integrity checksums.

The completed runs used NumPy 2.2.6, pandas 2.3.3, PoseBusters 0.6.5, PyArrow 25.0.1, and RDKit 2026.3.5. The release artifacts are under `/mnt/weka`, not a home directory.

## Conclusion

The Qwen full-campaign validation and the LoQI ≥128-atom tail validation
completed and published checksummed, merge-compatible releases. Qwen achieved
88.4660% end-to-end structurally valid yield over the full campaign and covered
98.5443% of molecules with at least one valid conformer. The validated LoQI
tail achieved 20.1169% end-to-end structurally valid yield and 89.4118%
molecule coverage on the much harder ≥128-total-atom subset. The separate
budget-matched LoQI Firebird production also completed generation for all
1,763,929 Qwen molecules, producing 127,221,015 conformers with zero recorded
generation failures. Its 1,759,169-molecule `<128` bulk still needs transfer,
normalization and common-profile validation before a complete LoQI-versus-Qwen
comparison can be reported; the transfer is currently in progress.
