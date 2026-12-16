# ChEMBL34 unminimized conformers and YSU CPU plan

Production submitted on 16 December 2026 on YSU. The full run uses 192 CPUs and includes MMFF94s single-point scoring. See the [submitted jobs](#submitted-jobs) for the output path, dependencies and completion checks.

## Scope and original pilot estimates

Keep the generated conformers unminimized. No force-field optimization, coordinate relaxation or changes to the archived XYZ are part of this plan. Write every derived quantity into a separate table. Single-point MMFF94s scoring, if included, evaluates energy with the generated heavy atoms fixed. Use a temporary copy for the project's common hydrogen treatment and retain the original hydrogen coordinates in the release.

Both sets contain the same eligible parent IDs. Compute molecular descriptors once for the 1,763,929 original inputs, including coverage flags for the 23,755 without a valid conformer. Calculate 3D properties only for rows passing all recorded checks. If processing the full valid pool, derive the smaller release's tables by joining on source keys.

| Cumulative workload | Expanded sample CPU-hours | Full valid pool CPU-hours | Sample at 96 CPUs | Full at 96 CPUs |
| --- | ---: | ---: | ---: | ---: |
| Molecular descriptors and 3D shape | 15.2 | 146.8 | 13–16 min | 2.0–2.6 h |
| Also include fixed-geometry single-point energies | 59.8 | 592.5 | 50–63 min | 8.2–10.3 h |
| Also include the 10,000-molecule matched diversity panel | 62.8 | 595.5 | 52–66 min | 8.3–10.4 h |

These pre-launch estimates use 60–75% CPU utilization after allocation. They predate the production optimization that reuses one force field within a molecule while passing each conformer’s coordinates explicitly. Allow roughly 2–3 hours for descriptors alone or 8–11 hours with energies and the matched panel for the full valid pool. Queue delays, implementation, manual review and unexpectedly slow storage are separate. Validate actual Zarr read and result write throughput on production-sized shards before scaling. At 192 concurrent CPUs, with comparable throughput per worker, the full workload including single points and the panel would take about 4–6 hours.

## Inputs and provenance

Use the following YSU paths relative to `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/`.

| Input | Contents |
| --- | --- |
| `chembl34-qwen-loqi-v1` | Full source index, 1,245,841,135 valid conformers across 1,740,174 eligible parents. Read valid rows and their original coordinates here. |
| `chembl34-qwen-loqi-valid-10pct-v1` | Uniform 10% sample within generator, 124,584,114 rows. Use this for estimates under the original sampling design. |
| `chembl34-qwen-loqi-valid-10pct-plus-v2` | The same 128 parts plus `conformers/part-00128.parquet`, covering 1,740,174 molecules and 124,669,425 rows. Use this for the portable release. |

The supplement drew one valid attempt uniformly from the pooled Qwen and LoQI valid attempts for each previously absent eligible ligand. The draw used seed 20261216 and sorted ligand IDs. It added 75,970 Qwen and 9,341 LoQI rows, including 319 molecules with at least 128 total atoms. The other 23,755 parents had no valid attempts. The supplement is intentionally enriched for low-budget molecules. Label these rows with `is_supplement` in derived tables. Keep the 16 previously recorded validation checks and original float32 coordinates intact.

Match conformer tables by `(ligand_id, generator, attempt_id)`. Never join solely on attempt number. Use `total_atom_count` including H for the 128-atom split. The two methods store different numbers of explicit H atoms. Preserve template atom order when loading the generated XYZ. Discard the template's own 2D coordinates.

### Identity screen completed on v2

Job 451139 ran the [template audit](../scripts/audit_chembl34_sample_identity.py) on all 129 parts. RDKit read all 1,720,081 Qwen and 1,446,248 LoQI templates. After removing ordinary explicit hydrogens, 1,425,333 of the 1,426,155 paired ligand IDs had identical canonical isomeric SMILES. The other 822 pairs matched after removing stereo annotations.

| Paired IDs | Compared | Stereo disagreements | Rate |
| --- | ---: | ---: | ---: |
| Fewer than 128 atoms | 1,423,742 | 794 | 0.056% |
| At least 128 atoms | 2,413 | 28 | 1.160% |
| Total | 1,426,155 | 822 | 0.058% |

The review list is `chembl34-qwen-loqi-valid-10pct-plus-v2-template-disagreements.parquet` beside the archive. It contains the IDs and both template SMILES. None came from the supplement, whose molecules were absent in v1 and each have only one sampled row. The screen compares stored 2D templates. It cannot determine which stereo labels match the intended molecule or whether the 3D geometries are correct. It also cannot assess unpaired IDs. Keep the 822 out of paired statistics until each is reconciled with the authoritative isomeric input and stereo inferred from XYZ. Apply the same check to the full-index panel, which can contain different pairs. Keep the existing sample and validation history intact. Document any corrections in a separate version.

## Calculation stages

1. **Identity and molecule properties.** Check the original isomeric input against each stored template, standardizing the treatment of hydrogens. Compare atom count, graph, isotope, charge and specified stereo. Investigate disagreements before pooling methods. Record statuses by source. Keep a row for each original parent, including zero-valid parents with a coverage flag. Compute molecular weight, calculated logP, TPSA, hydrogen bond donor and acceptor counts, strict rotatable bonds, ring count, fraction of sp³ carbons, heavy and total atom counts and Murcko scaffold. Use a separate flag for acyclic molecules. Compare the existing atom and rotor counts with the validation summaries.
2. **Shape and optional energy for every valid row.** For the full pool, process source shards in coordinate order using the validity mask. For a sample-only run, read the 129 portable parts. Compute mass-weighted heavy-atom radius of gyration, three principal moments of inertia and two normalized ratios. Check for residual special hydrogens after hydrogen removal and define a consistent policy before including those cases. If scoring energies, use the [project energy protocol](../src/casf_benchmark/analysis/common_protocol.py) for MMFF94s. Rebuild H coordinates for both generators on a copy, confirm heavy atoms remain fixed to within 1e-10 Å, then score without minimization. Store kcal/mol, a status and the offset from the lowest finite energy for the same verified molecule in the same pool. Never rank unrelated molecules by absolute energy. Missing parameters, nonfinite energies, failed loads and identity disagreements get explicit statuses. Do not silently substitute a second force field.
3. **Matched panel from the full source.** Use seed 20261216, 9,750 molecules below 128 total atoms and 250 at or above 128, each with at least 50 valid rows per method and compatible templates. Within each size group, stratify by rotatable bonds and sample ligand IDs without replacement. Retain the eligibility counts and exact sampling weights. Oversampling large molecules makes size-specific reporting essential. Sample 50 conformers per method without replacement. Select on eligibility before examining energies. Report the smaller-budget populations separately using the largest available matched budget up to 10. For singleton pairs, report cross-method similarity only. The 50-per-method panel does not represent rigid, low-budget molecules.
4. **Diversity and complementarity.** Verify a stereo-preserving heavy-atom map. Compute one symmetry-aware aligned heavy-atom RMSD matrix per pooled ensemble with a single RDKit thread. The pilot used a 256-match cap. Check molecules that reach the cap at a larger limit, and flag unresolved cases. Use Butina clustering at 0.5, 1.0 and 1.5 Å, unweighted torsion fingerprint distances where torsions exist, within-method redundancy, and nearest-neighbor coverage in both directions. Report shared and method-exclusive clusters at each threshold. Compare Qwen-only, LoQI-only and equal mixtures at the same **total** draw size. Compute exact expected occupancy of the fixed pooled clusters using independent hypergeometric draws from each method. Reuse distances across budgets and resamples. Bootstrap over molecules, reporting uncertainty by size and flexibility. Avoid treating conformers of the same ligand as independent observations.

## Measured costs

The [benchmark](../scripts/benchmark_chembl34_release.py) uses the YSU `research_cpu` partition. Timing jobs 451131 and 451133 used RDKit 2026.03.5, NumPy 2.2.6 and PyArrow 25.0.1. Only the measured preparation, descriptor, shape and single-point times enter these estimates. The earlier pilots also tested minimization on temporary copies. Those measurements are excluded and that code has been removed. The original structures were never overwritten.

| Component | Pilot process CPU time | Expanded sample CPU-hours | Full valid pool CPU-hours |
| --- | --- | ---: | ---: |
| Molecular properties and scaffolds | 4.993 s for 4,096 parents | 0.60 | 0.60 |
| RDKit preparation and shape | 3.893 s for 9,216 random rows | 14.63 | 146.20 |
| Single-point energy only | 11.869 s for 9,216 random rows | 44.60 | 445.67 |
| Matched panel, grouped reads, controls and resampling | 104 paired ligands timed, 103 mapped | ~3 budgeted | ~3 budgeted |

The 9,216 randomly drawn rows came from 44 distinct parts of the original 10% sample. The same measured per-row rate is used for the 85,311 supplemental rows and the full valid pool. Single points succeeded for 9,196 rows. The other 20 lacked parameters. The separate 153 large stress cases are excluded from extrapolation. Most input reads and production result writing were outside the timed sections. The original raw timing logs are `chembl34-qwen-loqi-valid-10pct-plus-v2-cpu-pilot.json` and `chembl34-qwen-loqi-valid-10pct-plus-v2-retry-pilot.json` in the parent directory.

### Exhaustive pairwise analysis is a separate workload

The 10,000-molecule panel estimate does not cover every pair of generated conformers. Summing n(n−1)/2 over molecules, where n is the combined Qwen and LoQI valid count for each molecule, gives **599,660,109,923 within-molecule pairs** before identity exclusions. A rough scaling from 100-conformer matrices (4,950 pairs each) gives ~4,200 additional CPU-hours for RMSD, three clusterings and torsion distances. That is about 2.4–3.1 days on 96 CPUs on its own. This is an order-of-magnitude estimate. Clustering costs, symmetry matching and memory requirements can change considerably at full ensemble sizes. Benchmark full-size ensembles separately before committing to exhaustive analysis.

### Repeat the coverage and fixed-geometry checks

These commands build the coverage supplement and rerun only the fixed-geometry portions of the timing checks. Run them inside matching CPU allocations from the repository root, using a new output directory. The coverage job originally used 20 CPUs and 72 GiB. Request 96 GiB for headroom. The pilots used 14 CPUs with 48 GiB and 26 CPUs with 78 GiB respectively. The template audit used 42 CPUs and 132 GiB. It completed in 67 s and used 0.53 CPU-hours. The first pilot used the default settings shown in the benchmark script. The second pilot used a different seed.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
parent=/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final
root="$parent/chembl34-qwen-loqi-v1"
base="$parent/chembl34-qwen-loqi-valid-10pct-v1"
work=$(mktemp -d "$parent/reproduce-XXXXXXXX")
python -m casf_benchmark.validation.complete_sample_coverage \
  --root "$root" --base "$base" --output "$work/sample" --seed 20261216 --workers 18
python scripts/benchmark_chembl34_release.py --root "$root" --sample "$base" \
  --output "$work/cpu-pilot.json"
python scripts/benchmark_chembl34_release.py --root "$root" --sample "$base" \
  --output "$work/second-pilot.json" --seed 20261217 --parts 32 --workers 24 \
  --rows 192 --extra 10 --descriptors 0 --panel 0 --large_panel 0
python scripts/audit_chembl34_sample_identity.py --sample "$work/sample" \
  --output "$work/template-disagreements.parquet" --workers 40
```

## Submitted jobs

All output is under `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-loqi-properties-v1`. Original coordinates and validation data are read-only inputs. The output's `code/` directory contains a snapshot of the modules and Slurm entry point. The setup used `python -m casf_benchmark.validation.release_properties prepare` with 48 tasks and four workers. Each task receives an explicit list of shards weighted by valid rows, total atoms and number of molecules. The launcher limits native thread pools to one thread per process.

| Slurm job | CPUs | Work and dependencies |
| --- | ---: | --- |
| `451172` | 4 | Six-shard production check, completed with 97,327 rows. 97,176 energies scored and 151 missing-parameter statuses. |
| `451174` | 48 × 4 | [Fixed-geometry calculations](../src/casf_benchmark/validation/release_properties.py) for 7,965 source shards, including reuse of the six verified checks. |
| `451226` | 12 | [Reconciliation](../src/casf_benchmark/validation/finalize_release_properties.py) after all array tasks terminate. Verify hashes, retry incomplete shards, join by ligand ID and check aggregate and per-molecule counts. |
| `451227` | 8 | After a successful merge, project the full results onto all 129 v2 parts in original sample order. |
| `451238` | 24 | After a successful merge, run [matched diversity](../src/casf_benchmark/validation/release_diversity.py) on the stratified 10,000-molecule panel and two low-budget controls of 1,000 molecules each. |

Single points use the same common hydrogen preparation for both methods. Reuse the MMFF94s field within one molecular graph and evaluate each XYZ array explicitly. Check selected scores against individually built fields. Fall back to individual calculations for unsupported batch behavior or an excessive coordinate extent. The code never calls an optimizer. Keep missing parameters, numerical failures and force-field exceptions distinct. Molecule-level template comparison determines whether pooling the two methods for a given parent is appropriate. The single-point measurements are source-specific and remain available for review regardless of pooling eligibility.

Check for `COMPLETE`, `sample/COMPLETE` and `panel/COMPLETE` independently. The main tables are `molecules.parquet`, `identity_review.parquet`, `ensembles/*.parquet` and `conformers/*.parquet`. Check `dataset.json` for status counts and `checksums.sha256` for file digests. Sample projection produces `sample/conformers/part-*.parquet` with the same source keys. Join on the full three-column key even when part order agrees.

Panel selection requires template agreement with the parent. The paired panel records source attempts, nearest-neighbor RMSD, torsion distances, mapping status and symmetry flags. The cluster summary reports counts, redundancy, cross-coverage and expected occupied clusters for 10, 20 or 50 draws when possible. `intervals.parquet` excludes possible symmetry-cap cases. It reports molecule-level bootstrap means and 95% intervals by stratum, rotor bin and RMSD threshold. Groups smaller than 20 receive means only. The `rotors_min` bin starts are 0, 3, 4, 5, 10, 20 and 40. Review chemical identity, missing-energy and capped symmetry cases before release.
