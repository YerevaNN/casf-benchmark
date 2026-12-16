# Additional checks for the benchmark

These files supplement the [frozen paper](../../README.md). Read the
[generator records](../../../docs/paper-release/GENERATORS.md) for the
checkpoints, source revisions and limitations. The normal release verifier
checks the receipts and their links to the paper offline.

## CDPKit

The [query comparison](rebuilt-queries.json) covers 364 selected complexes,
4,725 ligand features and 2,475 interaction features. The replay starts with
the archived native structures and fold assignments. Feature perception
reproduced the feature types, geometry, orientation policy, atom membership,
contacts and coordinates rounded to ten decimal places, with multiplicity.
Enumeration order varied, including the order of atoms within a feature.
That affects the feature identifiers and which subsets are sampled.

After checking the feature contents, the replay uses the archived feature
records in their original order. All 22 JSONL files, 22 CDF files and both
the parent and query manifests matched their original hashes. This covers
809 parents and 57,459 queries. The implementation hashes differ from the
[original manifest](query-manifest.json). Output equivalence here depends
on the supplied feature ordering. A fresh unordered run changed the query
files for 21 of 22 ligands even in the original Python environment.

The [primary screen](primary-screen.json) rebuilt candidate databases from
the Qwen, LoQI and two RDKit SDF libraries. It compared 601 queries against
4,000 candidates each, with zero differences in 2,404,000 match decisions.
Nineteen ligands had eligible primary queries. This test uses the archived
query files whose hashes were reproduced above. Other settings and held-out
pose screens still use archived matches. The existing pharmacophore replay
checks the allocation summaries independently.

Run from the repository root with Python 3.10.20 and the package versions in
[rebuilt-queries.json](rebuilt-queries.json). The experiment archive contains
the original CDPKit 1.3.0 wheel. Choose new output folders.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
archive=/mnt/weka/mbedrosian/release-artifacts/casf-benchmark/experiments-2026-12-11
python scripts/paper_reproduction/rebuild_queries.py --archive "$archive" --output queries-check
python scripts/paper_reproduction/screen_primary.py --archive "$archive" --output screen-check
```

## ChEMBL3D

The 22 source URLs match [KiltHub v1](https://doi.org/10.1184/R1/31428449.v1).
The unpacked metadata and utility files match the published MD5 checksums.
[Release metadata](chembl3d/release.json) includes the download IDs.
The publisher's [archive checksums](chembl3d/ARCHIVE_SHA256SUMS) cover the
compressed files. The original compressed files were unavailable for comparison.
[Local SHA-256 records](chembl3d/local.sha256) cover the topology index,
topology SDFs, metadata and all 1,908 files in the coordinate, atomic number
and molecule ID arrays for the 73 atom-count groups used for the benchmark.
The [export jobs](../chembl3d-export-jobs.json.gz) identify the exact selected
records and energies. Run the following from the parent of the unpacked
chembl3d and chembl3d_index directories, using an absolute path to the repo.

```bash
sha256sum -c "$repo/paper/reproduction/provenance/chembl3d/local.sha256"
```

## PLINDER validity

[Candidate masks](plinder/sensitivity-masks.npz) cover the 219,067 supplied
conformers for the ten main methods. Keys combine the method label and the
first 16 hexadecimal digits of the SMILES SHA-256. The [inventory](plinder/mask_inventory.csv)
and [source digests](plinder/mask-sources.json) distinguish archived checks
from reruns. For Qwen the masks use only the original 21,947 candidates.
Both independent torsion masks were recomputed. Among the 220 method and
ligand combinations, 216 pass counts match the manuscript. The Qwen prefix
has one extra pass for chloramphenicol. Restoring the missing energy check
in five FlowR pools removed four passes in total across actinonin, amprenavir
and trichostatin A. The masks are sensitivity data. Do not substitute them
for the manuscript's original counts or infer identical candidate membership
from equal counts. No new PLINDER-wide PoseBusters run was needed to compare
the saved masks with the current manuscript.

## Core and ref before PoseBusters

The [raw inventory](raw-pools.csv.gz) covers all 14,512 fixed-budget generated
pools used in the paper, including the extra ref rows for the four-model
comparison. An entry represents a method on one molecule. The ChEMBL-count
draw uses indices from the same pool. The stored ChEMBL3D baseline has its
own export procedure. Raw here means after each method's internal processing
and before the common PoseBusters screen.

The additional Weka archive holds 5,536 SDFs (13,146,438,096 bytes and
5,511,353 candidates). These include all 1,138 primary Qwen pools, 3,132
additional Qwen ref pools, all 1,138 FlowR pools, and 32 pools each for LoQI,
Torsional Diffusion, MCF and NExT-Mol. The audit compared the printed XYZ
columns in order, including repeated coordinates, against the retained SDFs
and checked the attempt indices at each available budget. The status
`verified` describes this coordinate test. Topology differences are recorded
separately. Each additional source file was copied and checked by SHA-256.

The other 8,976 entries had no adjacent untiered SDF. In 6,057 of these,
the entire fixed pool survived. For 2,919 pools, 485,199 rejected candidates
in total are absent from the retained files. The original results and counts
remain available. This limits independent replay of the rejection step.

```bash
raw=/mnt/weka/mbedrosian/release-artifacts/casf-benchmark/paper-pre-pb-2026-12-16
(cd "$raw" && sha256sum -c checksums.sha256)
python scripts/paper_reproduction/check_pool_order.py --archive "$raw" --output order.csv
```

The original Weka paths in the coordinate manifest allow a fresh inventory
with `python scripts/paper_reproduction/audit_raw_pools.py --output pools.csv.gz`.
Use its optional `--archive` argument with a new directory to copy source SDFs.

### Atom order in Qwen ref pools

The original loader put coordinates from every SDF record onto the first
record's graph. Equal SMILES can have different atom orders. Across the
recovered pools, 133 showed differences in V2000 element or bond fields.
These can include differences in bond direction or aromatic representation.
[Forty pools](order-check.csv) had at least one change in element order.
The corrected loader maps the atoms of compatible records before assembling
the pool. It leaves the original files untouched. The legacy option exists
for the paired comparison.

The [3AI8 replay](3ai8.json) ran both paths with the same 918 1.7B FSQ
candidates and unchanged sampling indices. Mapping increased the number of
passes from 4 to 918. At the ChEMBL count both candidates passed after
mapping, with a best RMSD of 0.471 Å. In the fixed pool, the closest
distance decreased from 0.278 to 0.179 Å. The legacy replay gave one
0.5 Å cluster versus two in the frozen table input, so the replay should
not be treated as an exact reconstruction of all original measurements.
The [frozen paper](../../README.md) retains its original values.

```bash
topologies=/mnt/weka/mbedrosian/data/chembl3d/topologies
python scripts/paper_reproduction/check_atom_order.py --topologies "$topologies" --output paired.json
python scripts/paper_reproduction/check_ref_changes.py --topologies "$topologies" --output sensitivity.json
```

The [targeted sensitivity check](ref-sensitivity.json) examined all 133
flagged pools. Mapping changed coordinate order for 2,043 candidates in
45 pools, including five pools where element order alone could not detect
the difference. It reran PoseBusters on those candidates and kept the
original decisions for all other indices. Atom mapping tries a stereo-aware
match first. If only stereochemistry differs, connectivity determines the
order and the 3D coordinates remain unchanged for the identity checks.
No conformers were redrawn. The replay used RDKit 2026.03.5 and
PoseBusters 0.6.5, with one worker for each pool. The archived pass counts
and best distances were checked before replacing any values in memory.

[The resulting estimates](ref-summary.csv) show no change in the number of
fixed-budget hits at either threshold. For 1.7B FSQ, mean Best RMSD changes
from 0.327585 to 0.327490 Å. At the ChEMBL count, hits at 0.75 Å increase
from 789 to 790 of 1,044. At 0.5 Å a gain on 3AI8 and loss on 3P58 cancel.
The largest changes to validity are 1EOC for 0.6B FSQ (2 to 928 passes)
and 3AI8 for 1.7B FSQ (4 to 917). The paired two-worker 3AI8 replay above
returned one more pass. Neither check establishes exact historical rejection
decisions. A revised manuscript would require a consistent fresh evaluation
of affected pools, including clustering, energy and budget analyses.
