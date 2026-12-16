# Generated conformer production and validation report: Qwen and budget-matched LoQI

**Report date:** 2026-12-13

**Run status:** Qwen full-campaign and both components of the budget-matched
LoQI production campaign are complete, normalized, structurally validated, and
published as checksummed releases on YSU

**Validation profile:** `generated_conformer_structural_validity_v1`

**Validation profile SHA-256:** `b330338cdff8a305f102b76cf5f9e0c3735f1f59d22d478ef5d41564136b3de5`

**Statistics profile:** `generated_conformer_statistics_v1`

**Statistics configuration SHA-256:** `7acb6a5a4354fe51cf4653f523bd5b2de443259b66ad7746fabd6882c6a092fa`

## Scope and interpretation

This is the consolidated source of truth for the completed Qwen v22 and
budget-matched LoQI ChEMBL34 production campaigns, their storage layout,
structural-validation protocol, headline statistics, large-molecule diagnosis,
and reproducibility status.

> **Correction (2026-12-09):** An earlier version of this report conflated the
> fixed-budget `chembl34-1k-x1k-firebird-v6-4gpu` benchmark with the final LoQI
> production campaign. The one-million-attempt benchmark contains 1,000
> molecules with 1,000 attempts each; it is not the requested Qwen-matched
> production dataset. The actual final LoQI production is the union of
> `loqi-qwen10-lt128-v1` and `loqi-qwen10-ge128-v1`. Firebird's independent
> verification receipts show that this union covers all 1,763,929 Qwen
> molecules with exactly one tenth of each Qwen budget: 127,221,015 successful
> LoQI conformers and zero generation failures. Both components have now been
> run through the same 16-check PoseBusters profile and published in
> merge-compatible `parquet_zarr_v1` releases.

This report records the completed structural-validation runs for:

- **Qwen v22:** the full ChEMBL34 generation campaign, containing 1,763,929 molecules.
- **LoQI `<128`:** 1,759,169 molecules and 126,760,209 attempts.
- **LoQI `≥128`:** 4,760 molecules and 460,806 attempts.

The two LoQI components are disjoint and their union is the same 1,763,929-molecule
population used by Qwen. The campaign-level totals are therefore population
matched, although the generated-ensemble budgets differ by design: LoQI used
exactly one tenth of each Qwen budget. The published component statistics do not
contain an explicit cross-release molecule-paired join, so paired per-molecule
claims should be generated separately rather than inferred from pooled rates.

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

The `<128` component was transferred to YSU, normalized into the same storage
contract as the `≥128` complement, and validated over all 7,042 shards. Final
reconciliation job `432432` completed successfully on 2026-12-11, publishing
the release marker, statistics, transfer manifest, and checksums. The two
component releases together cover all 1,763,929 molecules and 127,221,015 LoQI
attempts.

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

| Metric | Qwen v22, full campaign | LoQI, full budget-matched campaign |
|---|---:|---:|
| Molecules | 1,763,929 | 1,763,929 |
| Generation attempts | 1,272,210,150 | 127,221,015 |
| Successful generations | 1,260,709,741 | 127,221,015 |
| Failed generations | 11,500,409 | 0 |
| Generation success rate | 99.0960% | 100.0000% |
| Structurally valid conformers | 1,125,474,049 | 120,367,086 |
| Validity among successful generations | 89.2731% | 94.6126% |
| End-to-end valid yield among attempts | 88.4660% | 94.6126% |
| Molecules with at least one valid conformer | 1,738,251 | 1,725,616 |
| Molecules with zero valid conformers | 25,678 | 38,313 |
| Molecule coverage | 98.5443% | 97.8280% |
| Zero-valid molecule rate | 1.4557% | 2.1720% |
| Validator-error rows | 58 | 0 |

The composite validity count is an intersection of all 16 checks. Individual check failures overlap, so their failure counts must not be added together to explain the composite invalid count. The 58 Qwen validator-error rows were retained as indeterminate failures rather than silently dropped.

The LoQI components differ sharply by molecular size:

| Metric | LoQI `<128` | LoQI `≥128` |
|---|---:|---:|
| Molecules | 1,759,169 | 4,760 |
| Attempts | 126,760,209 | 460,806 |
| Structurally valid conformers | 120,274,386 | 92,700 |
| Structural-validity rate | 94.8834% | 20.1169% |
| Molecules with at least one valid conformer | 1,721,360 | 4,256 |
| Molecules with zero valid conformers | 37,809 | 504 |
| Molecule coverage | 97.8507% | 89.4118% |
| Validator-error rows | 0 | 0 |

## Molecule-level statistics

These values give each molecule equal weight, unlike the pooled counts above, which give more weight to molecules with larger generation budgets.

| Statistic | Qwen mean (95% bootstrap CI) | LoQI `<128` mean (95% bootstrap CI) | LoQI `≥128` mean (95% bootstrap CI) |
|---|---:|---:|---:|
| Generation success fraction | 99.1244% (99.1151–99.1336%) | 100.0000% (100.0000–100.0000%) | 100.0000% (100.0000–100.0000%) |
| Conditional structural-validity fraction | 89.6428% (89.6150–89.6714%) | 94.7647% (94.7388–94.7922%) | 19.6388% (18.9831–20.3310%) |
| End-to-end valid-yield fraction | 88.9865% (88.9581–89.0148%) | 94.7647% (94.7366–94.7916%) | 19.6388% (18.9546–20.3122%) |
| Molecule coverage | 98.5443% (98.5272–98.5626%) | 97.8507% (97.8289–97.8721%) | 89.4118% (88.5714–90.2941%) |
| Zero-valid molecule rate | 1.4557% (1.4375–1.4723%) | 2.1493% (2.1293–2.1703%) | 10.5882% (9.7269–11.4916%) |

The full LoQI union has a molecule-weighted mean structural-validity fraction
of 94.5620%, 97.8280% molecule coverage, and a 2.1720% zero-valid rate. A joint
bootstrap interval is not reported because the two disjoint component releases
were bootstrapped independently.

## Individual primary checks

The eligible denominator is successful generations: 1,260,709,741 for Qwen and
127,221,015 for the full LoQI union.

| Check | Qwen pass | Qwen fail | Qwen missing | Qwen pass rate | LoQI pass | LoQI fail | LoQI missing | LoQI pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coordinate finite | 1,260,709,741 | 0 | 0 | 100.0000% | 127,221,015 | 0 | 0 | 100.0000% |
| File loads | 1,260,709,683 | 0 | 58 | 100.0000% | 127,221,015 | 0 | 0 | 100.0000% |
| Reference loads | 1,260,709,683 | 0 | 58 | 100.0000% | 127,221,015 | 0 | 0 | 100.0000% |
| Sanitisation | 1,260,709,683 | 0 | 58 | 100.0000% | 127,221,015 | 0 | 0 | 100.0000% |
| InChI convertible | 1,260,620,688 | 88,995 | 58 | 99.9929% | 127,212,048 | 8,967 | 0 | 99.9930% |
| All atoms connected | 1,260,709,683 | 0 | 58 | 100.0000% | 127,221,015 | 0 | 0 | 100.0000% |
| No radicals | 1,260,709,683 | 0 | 58 | 100.0000% | 127,221,015 | 0 | 0 | 100.0000% |
| Molecular formula | 1,260,612,392 | 0 | 97,349 | 99.9923% | 127,210,988 | 0 | 10,027 | 99.9921% |
| Bonds | 1,260,612,392 | 0 | 97,349 | 99.9923% | 127,210,988 | 0 | 10,027 | 99.9921% |
| Tetrahedral chirality | 1,194,634,773 | 65,977,619 | 97,349 | 94.7589% | 121,463,463 | 5,747,525 | 10,027 | 95.4744% |
| Double-bond stereochemistry | 1,254,010,307 | 6,602,085 | 97,349 | 99.4686% | 126,835,275 | 375,713 | 10,027 | 99.6968% |
| Bond lengths | 1,244,249,975 | 16,459,708 | 58 | 98.6944% | 127,004,001 | 217,014 | 0 | 99.8294% |
| Bond angles | 1,249,286,083 | 11,423,600 | 58 | 99.0939% | 126,951,803 | 269,212 | 0 | 99.7884% |
| Internal steric clash | 1,196,592,654 | 64,117,029 | 58 | 94.9142% | 126,809,098 | 411,917 | 0 | 99.6762% |
| Planar aromatic rings | 1,260,489,844 | 219,839 | 58 | 99.9826% | 127,107,693 | 113,322 | 0 | 99.9109% |
| Planar double bonds | 1,259,221,983 | 1,487,700 | 58 | 99.8820% | 126,439,548 | 781,467 | 0 | 99.3857% |

Across the full LoQI campaign, the largest single-check loss is tetrahedral-
chirality agreement, followed by double-bond planarity. The `≥128` tail is a
small fraction of the population but is much harder: its 20.1169% composite
validity contrasts with 94.8834% for the `<128` bulk. Qwen's largest
single-check losses are tetrahedral-chirality agreement and internal steric
clashes.

## LoQI `≥128` component composition

The large-molecule complement has the following composition:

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

## LoQI large-molecule diagnosis and stereochemistry sensitivity

LoQI generated all 460,806 requested `≥128` conformers, with no generation
failures or validator errors. The 20.1169% strict-validity rate is therefore not
a runtime failure: it is the fraction passing all 16 structural checks. The
large-molecule conformers all passed the coordinate, loading, sanitisation,
connectivity, radical, formula, and bond-graph checks. The dominant strict
failure was tetrahedral-chirality agreement:

| Check | Pass | Fail | Pass rate |
|---|---:|---:|---:|
| Tetrahedral chirality | 107,057 | 353,749 | 23.2326% |
| Double-bond stereochemistry | 445,394 | 15,412 | 96.6554% |
| Bond lengths | 409,863 | 50,943 | 88.9448% |
| Bond angles | 405,134 | 55,672 | 87.9186% |
| Internal steric clash | 448,374 | 12,432 | 97.3021% |
| Aromatic-ring planarity | 436,738 | 24,068 | 94.7770% |
| Double-bond planarity | 380,118 | 80,688 | 82.4898% |

The exact check intersections, computed from all 27 per-conformer validation
Parquet files rather than from marginal check rates, are:

| Validity definition | Passing conformers | Conformer rate | Molecules covered | Molecule coverage |
|---|---:|---:|---:|---:|
| Strict: all 16 checks | 92,700 | 20.1169% | 4,256 | 89.4118% |
| Exclude tetrahedral chirality only | 343,915 | 74.6334% | 4,691 | 98.5504% |
| Exclude tetrahedral and double-bond stereochemistry | 346,729 | 75.2440% | 4,712 | 98.9916% |
| Identity only: finite coordinates, valid graph and matching formula/bonds | 460,806 | 100.0000% | 4,760 | 100.0000% |

The 75.2440% result is a secondary **non-stereo structural-validity** endpoint;
it is not a replacement for strict validity. A conformer with the wrong
specified stereoisomer is not a fully valid conformer of the intended molecule,
even when its graph and local geometry are otherwise acceptable. The remaining
24.7560% non-stereo failures are real geometry failures, principally involving
bond lengths, bond angles, or double-bond planarity.

The strict loss grows with the number of specified tetrahedral centers. Because
the check is all-or-nothing, one incorrectly realized center makes the entire
conformer fail:

| Specified tetrahedral centers | Molecules | Strict-valid conformers |
|---:|---:|---:|
| 0 | 70 | 79.2076% |
| 1–2 | 29 | 65.6552% |
| 3–5 | 165 | 63.6364% |
| 6–10 | 1,113 | 42.0753% |
| 11–20 | 2,528 | 10.6811% |
| ≥21 | 855 | 3.0757% |

Size has an additional effect even after stereochemical agreement is removed:

| Total atoms | Molecules | Strict validity | Non-stereo validity | Strict coverage | Non-stereo coverage |
|---:|---:|---:|---:|---:|---:|
| 128 | 343 | 33.9049% | 81.2243% | 97.6676% | 100.0000% |
| 129–140 | 2,905 | 25.1005% | 80.8787% | 92.8399% | 99.4492% |
| 141 | 171 | 11.9605% | 70.9036% | 84.2105% | 95.9064% |
| 142–150 | 1,065 | 6.9061% | 63.8801% | 81.7840% | 98.1221% |
| 151–172 | 276 | 5.3743% | 54.3237% | 75.7246% | 98.1884% |

This behavior is consistent with size extrapolation. The node-count distribution
bundled with the LoQI checkpoint contains 1,479,308 training records but only
198 records with at least 128 atoms (0.0134%), and its maximum is 141 atoms.
The production tail contains 1,341 molecules above that maximum. The production
configuration used the checkpoint's trained 25 diffusion steps, but deliberately
stored raw coordinates with `postprocess: none` and
`post_generation_minimization: false`. The evidence therefore supports two
conclusions: stereochemical errors dominate strict failure, and raw-coordinate
geometry also degrades beyond the model's training-size support. Minimization
may improve local geometry but should not be assumed to repair incorrect
chirality.

## Output artifacts and storage

The Qwen release and both LoQI component releases use the normalized `parquet_zarr_v1` storage contract, so they can be joined later without changing the logical schema. The Qwen source data was validated in place and was not copied or reformatted; the LoQI output was normalized into the same contract.

### Qwen v22

- Release root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final/qwen_v22_paper_validation_release_v1`
- Validation root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final/qwen_v22_structural_validation_v1`
- Completed validation shards: 896/896
- Approximate release size: 21 GiB

### LoQI `≥128`

- Release root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-ge128-v1/paper_dataset_v1`
- Validation root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-ge128-v1/structural_validation_v1`
- Completed validation shards: 27/27
- Approximate release size: 1.5 GiB

### LoQI `<128`

- Release root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-lt128-v1/paper_dataset_v1`
- Validation root: `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-lt128-v1/structural_validation_v1`
- Completed validation shards: 7,042/7,042
- Release state: `complete`; final reconciliation job `432432` exited successfully
- Published at: 2026-12-11 22:34 Yerevan time
- Approximate release size: 163 GiB

### Full LoQI budget-matched production

- Firebird `<128` source: `/mnt/fs2/casf-chembl34/experiments/loqi-qwen10-lt128-v1`
- Firebird `≥128` source: `/mnt/fs2/casf-chembl34/experiments/loqi-qwen10-ge128-v1`
- Firebird generation status: 1,763,929/1,763,929 molecules and 127,221,015/127,221,015 attempts independently verified
- YSU status: both disjoint components are present, normalized, validated, and checksummed
- Whole-production common-profile validation: complete for 7,069/7,069 shards
- Physical layout: two merge-compatible component releases; no redundant combined copy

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

## Tracked implementation

The implementation and audit surface for this report are tracked in the
repository:

- validation and statistics profiles:
  `src/casf_benchmark/config/generated_conformer_validation_v1.yaml` and
  `src/casf_benchmark/config/generated_conformer_statistics_v1.yaml`;
- binary LoQI validation, normalization, statistics, finalization, and Slurm
  orchestration: `src/casf_benchmark/validation/`;
- canonical Qwen Parquet/Zarr validation and finalization: the canonical modules
  in the same package;
- exact strict-versus-non-stereo intersection analysis:
  `src/casf_benchmark/validation/validity_sensitivity.py`;
- CPU submission and reconciliation entrypoints: the
  `scripts/*generated_dataset*` launchers; and
- logic tests: `tests/test_generated_conformer_*.py`,
  `tests/test_generated_dataset_*.py`,
  `tests/test_generated_validity_sensitivity.py`, and
  `tests/test_canonical_generated_dataset_validation.py`.

The frozen profile hashes computed from the tracked configuration files exactly
match the hashes in the published release receipts. The large-molecule
sensitivity table can be regenerated with:

```bash
python -m casf_benchmark.validation.validity_sensitivity \
  /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/experiments/loqi-qwen10-ge128-v1/structural_validation_v1/results \
  --output loqi-ge128-validity-sensitivity.json
```

## Reproducibility caveat

The release receipts pin the validation-profile hash, statistics-configuration
hash, package versions, per-shard source paths, result hashes, and final
checksums. The implementation, Slurm launchers, configuration files, sensitivity
analysis, and tests are now tracked together with this report. The production
runs predate that commit, so their receipts do not contain a contemporaneous Git
commit identifier. This is retrospective source tracking backed by matching
configuration hashes and output checksums, not proof that a named commit was the
exact checkout present on every worker.

## Conclusion

The Qwen full campaign and both disjoint LoQI components completed and
published checksummed releases under the same structural-validity profile.
Qwen achieved 88.4660% end-to-end structurally valid yield and 98.5443%
molecule coverage. Budget-matched LoQI generated one tenth as many conformers
with zero generation failures, achieved 94.6126% end-to-end structurally valid
yield, and covered 97.8280% of molecules with at least one valid conformer. The
LoQI aggregate hides a strong size dependence: the `<128` bulk achieved
94.8834% conformer validity, whereas the `≥128` complement achieved 20.1169%.
For the `≥128` component, 75.2440% of conformers and 98.9916% of molecules pass
all non-stereochemical checks; this secondary result shows that stereochemical
agreement is the dominant strict failure but does not make every large-molecule
conformer geometrically valid. The strongest evidence points to accumulated
stereocenter errors and extrapolation beyond LoQI's training-size support.
A separate molecule-keyed paired analysis is still required for paired model
effect estimates and confidence intervals.
