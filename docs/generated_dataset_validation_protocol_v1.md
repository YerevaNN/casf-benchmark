# Generated conformer dataset validation protocol v1

## Scope

This protocol validates topology-conditioned 3D conformer generation. The model
generates coordinates for an input molecular graph; it does not generate atom or
bond identities. Formula and connectivity checks are consequently storage and
reconstruction invariants, while stereochemistry and geometry are genuine
coordinate-dependent outcomes.

The raw generator artifacts remain immutable. Every validation result is tied to
the source shard checksums, a canonical validation-profile hash, and exact
software versions.

## Canonical dataset storage

The paper dataset should use the same `parquet_zarr_v1` shard contract used by
the final B200 Qwen campaign. The authoritative inspected Qwen source is
`chembl34-qwen-v22-v4-final/generated_dataset` (run ID
`chembl34-qwen-v22-v4-final`, generator `qwen_1p7b_fsq_v22`). It contains 896
sealed shards, 1,763,929 molecules, 1,272,210,150 requested attempts, and
1,260,709,741 accepted coordinate sets. Its native layout is:

```text
generated_dataset/
  run_manifest.json
  shards/
    shard_j<job>_r<rank>_<sequence>/
      attempts.parquet
      ensembles.parquet
      failures.parquet
      coordinates.zarr/
      topologies.sdf
      production_layout.json
      shard.json
      checksums.sha256
      token_streams/             # optional; Qwen audit data only
```

`production_layout.json` declares `attempts.parquet` as the authoritative
attempt table and `coordinates.zarr` as the authoritative uncompressed float32
coordinate store. `ensembles.parquet` indexes each ligand's attempt and
coordinate ranges; `failures.parquet` retains failed generations explicitly;
and `topologies.sdf` provides the ordered molecular graphs used to reconstruct
conformers. Qwen token streams are generator-specific audit data and must not be
fabricated for LoQI. This final campaign does not contain the older
`transfer_manifest.parquet`, `attempts.npy`, or `coords.f32.zlib` compatibility
files; validation must not require or manufacture them.

The source inventory is the ordered set of sealed `shard.json` receipts plus
each shard's `checksums.sha256`, tied to root `run_manifest.json` and the final
campaign evidence manifest. The separate paper release derives a
`source_manifest.parquet` from those receipts. It records run ID, full shard ID,
generator, attempt/success/failure/ligand/coordinate counts, job and rank,
source bytes, the shard checksum-manifest digest, the seal-receipt digest, and
the attached validation-sidecar digest. Source `shard.json` is a seal receipt
written after its payload inventory and is therefore deliberately not listed
inside its own `checksums.sha256`.

### Schema normalization

LoQI and Qwen must expose the same canonical columns. The legacy LoQI binary
reader maps `topology_id` to `ligand_id`, `method` to `generator`,
`attempt_index` to `attempt_id`, `coord_offset` to `coordinate_offset`, and
`coord_atoms` to `coordinate_count`. Producer-native names and status values
remain available in provenance metadata so the conversion is reversible.
Coordinate offsets, atom counts, atom order, attempt order, failed attempts,
seeds, configuration hashes, and target ordinals must not change during the
conversion.

Keep storage atom counts distinct from chemical descriptors. Qwen coordinates
contain heavy atoms only, whereas LoQI coordinates contain explicit hydrogens.
`coordinate_atom_count` is therefore the exact stored coordinate-row count;
`heavy_atom_count` is the RDKit heavy-atom count; and `total_atom_count` is the
standardized count after adding implicit hydrogens to the ordered topology.
Only the latter two may be used for cross-generator size strata.

All joins use explicit identifiers rather than row position. The validation
join key is `(run_id, shard_id, ligand_id, attempt_id)` and the source shard
digest is checked as an invariant. Qwen target ordinals are derived in memory
from the verified `ensembles.parquet` order; they are not added to or written
back into the source. A shard name is not globally identified by a job or rank
alone because each worker may seal multiple sequences; the complete shard ID is
required.

### Validation sidecars

Validation must not add columns to or rewrite generator outputs. Store each
frozen validation profile as a versioned sidecar. For a staged LoQI release the
sidecar lives beneath its normalized shard; for the already canonical Qwen
dataset it lives in a separate reference release so the production shard tree
and its digest remain unchanged:

```text
<shard_id>/validation/<profile_name>-<profile_hash>/
  conformers.parquet
  ensembles.parquet
  receipt.json
  checksums.sha256
```

The Qwen reference release has the equivalent
`validation/<profile_name>-<profile_hash>/shards/<shard_id>/` hierarchy and a
`source_manifest.parquet` that records the absolute source shard, original tree
digest, and sidecar digest. It contains no copied or reformatted attempt,
coordinate, topology, or token-stream files.

The conformer table contains the explicit join key, each individual check,
the composite result, and any error category. The ensemble table contains only
derived per-ligand counts and rates. The receipt records source digests,
profile/config hashes, software versions, row counts, timestamps, and output
digests. This permits another validation profile to coexist without changing
the generated dataset or mixing results in a paper table.

### Migration and publication sequence

Storage normalization and validation are one release workflow for legacy LoQI.
The Qwen path skips normalization because its existing shards already implement
the canonical contract. Use this sequence:

1. Freeze the source shard inventory and verify all existing checksums.
2. For legacy LoQI, build each normalized shard in a separate staging root using
   the shared schema adapter. For Qwen, read `attempts.parquet`,
   `coordinates.zarr`, and `topologies.sdf` directly and write only external
   validation sidecars.
3. Verify attempt/success/failure counts, identifier uniqueness, offset bounds,
   topology/atom order, decoded coordinate hashes, and equivalence between the
   Zarr and compact coordinate representations.
4. Attach completed structural-validation sidecars by exact join key and source
   digest, then verify that every attempted generation has exactly one outcome.
   Do not rebuild or copy Qwen generation data during this step.
5. Build the root transfer and release manifests, validate every shard tree,
   and atomically promote the staged root to the versioned paper-dataset path.
6. Retain the original artifacts until the promoted dataset has been
   independently reopened and all release checks pass. Any later cleanup is a
   separate, explicit operation.

This makes the Qwen layout the common storage contract for both generators
without invalidating the currently running validation or losing raw evidence.

## Primary endpoint: structural validity

Each generated conformer is checked independently. A conformer is structurally
valid only when all configured checks are present and pass:

1. coordinates are finite and have the expected atom count and order;
2. the reconstructed molecule loads, sanitizes, converts to InChI, is connected,
   and contains no radicals;
3. molecular formula and connectivity match the input topology;
4. tetrahedral and double-bond stereochemistry inferred from the generated 3D
   coordinates match the stereochemistry specified by the isomeric input SMILES;
5. heavy-atom bond lengths, bond angles, and nonbonded distances satisfy the
   frozen PoseBusters distance-geometry bounds; and
6. aromatic rings and trigonal-planar double bonds satisfy the frozen planarity
   thresholds.

The stereochemical reference must not contain coordinates. PoseBusters removes
stored stereochemical tags and re-infers stereochemistry from 3D whenever a
conformer is present. Using one generated conformer as the reference would make
the result depend on that arbitrary conformer and is not valid for this task.

Report every check separately in addition to the composite. At dataset level,
report generation success rate, conformer-valid fraction, per-molecule valid
fraction, the fraction of molecules with at least one valid conformer, and valid
counts stratified by generator, atom count, rotatable-bond count, and requested
budget.

## Statistical reporting instructions

Build the statistical report only from a verified release manifest and one
explicit validation-profile hash. Refuse to aggregate incomplete shards, mixed
profile hashes, duplicate global attempt keys, or validation rows whose source
digest does not match the generated shard. Record all input manifest and profile
hashes in the report receipt.

### Denominators and core rates

Keep generation, validation, and end-to-end yield distinct. For each generator
and for the combined dataset, report these integer numerators and denominators
alongside their rates:

- generation success = successfully decoded conformers / requested attempts;
- conditional structural validity = structurally valid conformers /
  successfully decoded conformers;
- end-to-end valid yield = structurally valid conformers / requested attempts;
- molecule coverage = molecules with at least one structurally valid conformer /
  requested molecules; and
- zero-valid rate = molecules with no structurally valid conformer / requested
  molecules.

Failed generations stay in requested-attempt denominators. Validator exceptions,
missing checks, and unsupported cases are reported as separate categories and
are not silently removed. For every individual structural check, report pass,
fail, missing, and error counts; the pass rate denominator is all successfully
decoded conformers eligible for that check.

### Population and ensemble summaries

Compute molecular descriptors once per topology, not once per conformer. Report
the number of unique molecules and the distribution of total atoms, heavy atoms,
rotatable bonds, rings, formal charge, and specified tetrahedral and double-bond
stereocenters. For integer-valued distributions and conformer counts per
molecule, report minimum, mean, standard deviation, median, 5th, 25th, 75th,
95th percentiles, and maximum.

At molecule level, retain requested, generated, failed, valid, invalid, missing,
and validator-error counts. Also retain conditional-valid and end-to-end-valid
fractions. The dataset report must show these distributions rather than only a
pooled conformer-level percentage, because molecules with larger generation
budgets must not dominate the interpretation.

### Frozen stratification

Define all bins in configuration before examining outcome rates. At minimum,
produce separate summaries by:

- generator;
- total-atom and heavy-atom bins, with an explicit `>128` total-atom stratum;
- rotatable-bond bins;
- requested conformer budget;
- generation tier; and
- generator crossed with each of the preceding strata.

Every stratum row includes its molecule count, requested attempts, successful
generations, structurally valid conformers, all core rates, and validator-error
count. Suppress or clearly flag inferential comparisons for strata below a
configured minimum molecule count, while retaining the raw counts.

### Paired LoQI--Qwen comparison

Compare generators only on the intersection of canonical `ligand_id` values
with matching topology hashes and requested budgets, unless the report labels a
comparison as unbalanced. Create one paired row per molecule with LoQI minus
Qwen differences for generation success, conditional validity, end-to-end
valid yield, and valid-conformer count. Report the mean and median paired
difference, win/tie/loss counts, and the number of eligible molecule pairs.

Use paired bootstrap confidence intervals by resampling molecules, never
individual conformers. Use a configured deterministic seed and configured
replicate count, and report 95% percentile intervals for molecule coverage,
zero-valid rate, generator-level molecule means, and paired generator
differences. Pooled conformer rates may be reported descriptively but must not
be given conformer-resampled confidence intervals.

### Required outputs

Write deterministic, machine-readable aggregate artifacts under the release
root, separate from per-shard validation sidecars:

```text
statistics/<profile_name>-<profile_hash>/
  dataset_summary.json
  molecule_summary.parquet
  check_summary.parquet
  stratum_summary.parquet
  paired_generator_summary.parquet
  receipt.json
  checksums.sha256
```

Sort tables by stable identifier columns before writing. `dataset_summary.json`
contains headline counts and rates; Parquet tables retain full integer counts,
rates, strata, and confidence intervals. `receipt.json` records the release and
validation hashes, statistics-config hash, software versions, bootstrap seed
and replicate count, timestamps, row counts, and output digests. Generate any
paper tables and plots from these artifacts rather than recomputing statistics
inside plotting code.

## Secondary analyses

Stereochemistry sensitivity is secondary to the frozen strict endpoint. Report
exact intersections from the per-conformer validation rows for: all primary
checks; all checks except tetrahedral chirality; all checks except tetrahedral
and double-bond stereochemistry; and the finite-coordinate/identity checks only.
Do not derive these intersections by adding individual failure counts, because
check failures overlap. Label the result that excludes stereochemical agreement
as **non-stereo structural validity**, never as full validity of the intended
stereoisomer. The tracked analysis is:

```bash
python -m casf_benchmark.validation.validity_sensitivity RESULTS_ROOT \
  --output validity-sensitivity.json
```

Energy is not part of the primary validity composite. The PoseBusters energy-ratio
module builds and minimizes a new 50-conformer UFF ensemble for each topology;
for these large flexible molecules its runtime has an extreme long tail and the
result depends on an unrelated reference-ensemble generation procedure. Energy
should instead be reported separately as MMFF94s single-point energy on the
unmodified generated coordinates, with unsupported molecules explicit and
relative energies interpreted only within a topology.

Ensemble diversity is also separate from per-conformer validity. Compute
symmetry-corrected heavy-atom RMSD only among structurally valid conformers, then
report unique conformer counts at predeclared RMSD cutoffs and paired coverage
curves. Benchmark this stage before running it over very large ensembles because
the exact pairwise calculation scales quadratically in conformer count.

Reference-conformer recovery can be reported only for molecules with an
independently resolved, stereochemically matching experimental reference. It must
not be inferred from the generated ensemble itself.

## Execution and audit requirements

- Validate source hashes before reading coordinates.
- Use restartable, atomic batches of whole molecules and deterministic final
  ordering. For the B200 scale, checkpoint at roughly 50,000 attempts rather
  than creating one file per molecule.
- Preserve failed generations in the denominator; do not treat them as merely
  missing validation rows.
- Treat missing checks and validator exceptions as indeterminate failures in the
  primary composite while retaining the error reason.
- Freeze the profile before the full run and never mix profile hashes in a paper
  table.
- Retain per-conformer Parquet results, per-shard receipts, and an aggregate
  manifest with source hashes, profile hash, software versions, and timestamps.

### Autonomous CPU submission

Both launchers submit only to `research_cpu`; workers request eight CPUs and no
GPU resources. Each submission creates a shard array plus an `afterany`
controller. The controller audits receipts, retries incomplete array indices,
builds statistics, verifies release checksums, and atomically publishes the
release.

Legacy LoQI binary shards require normalization:

```bash
scripts/submit_generated_dataset_workflow.sh RUN_ROOT \
  [VALIDATION_ROOT] [RELEASE_ROOT]
```

Existing Qwen Parquet/Zarr shards are validated without normalization or source
mutation:

```bash
scripts/submit_canonical_generated_dataset_workflow.sh \
  GENERATED_DATASET_ROOT qwen_1p7b_fsq_v22 \
  [VALIDATION_ROOT] [RELEASE_ROOT]
```

`CASF_MAX_PARALLEL` controls simultaneous shards and `CASF_MAX_RETRIES` controls
controller resubmissions. Defaults are 20 Qwen shards in parallel and two retry
rounds. A release is complete only when its root contains `COMPLETE`,
`dataset.json`, `checksums.sha256`, the statistics directory, and the applicable
source/transfer manifest.
