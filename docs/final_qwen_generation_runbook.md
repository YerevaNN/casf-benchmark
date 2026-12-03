# Final ChEMBL 34 Qwen generation runbook

All 66 logical jobs have finished generation and verified transfer. Both
unrestricted full-campaign audits passed on **2026-12-03**, covering **1,763,929
structures /1,272,210,150 terminal attempts /1,260,709,741 accepted geometries**.
The result has **645 zero-accepted structures**, whose complete attempt/failure
records remain present; no top-ups ran. See the final evidence in the validation
timeline and the run's `README.txt` before taking action. The commands below retain
the launch/recovery procedure for reproducibility, not an instruction to regenerate
this completed dataset. Operational close-out also passed: all 896 native receipts
and reclaim tombstones match, source duplicates are reclaimed, and the owned loops
are stopped. The handoff records the closed state and final completion-receipt hash.

## Frozen scope

This run generates unminimized Qwen/CoordToken conformers for the 1,763,929 structures
in the Qwen-compatible ChEMBL 34 parent-isomeric explicit-stereo v4 index. It does not
choose a lowest-energy conformer, optimize geometry, repair generated chemistry, or
silently remove failed attempts. The two-column input is consumed directly as
canonical isomeric SMILES plus its resolved `ch34_...` ID; that ID remains attached to
every generated attempt.

The complete Qwen index contract is:

```text
Index version: chembl34-parent-isomeric-explicit-encodable-stereo-v4
Qwen input: /mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/generation_smiles_qwen_compatible.smi
Molecules: 1,763,929 unique structures
Line format: <canonical isomeric SMILES> <resolved_id>
SHA256: dad7e67a62745b71065a9881614f860183be072d04b0ab54d80d90c11c54f91e
```

For example, `CCNCC ch34_070d85ddd27b46d448b44225`. Parse with RDKit 2026.09.2,
call `Chem.SetUseLegacyStereoPerception(False)`, and use `removeHs=False`. Some explicit
hydrogens encode required stereochemistry and must not be removed. The deterministic
newly assigned stereo is a reproducible modeling choice, not a claim of experimental
confirmation. The complete master contains 1,769,245 structures; exactly 5,316 are
absent from the Qwen file because current Qwen/FSQ vocabulary cannot represent their
stereochemistry. No stereochemistry was removed merely to force compatibility. The
index README and complete checksum manifest remain alongside the Qwen input; the Qwen
campaign itself is contracted only to the input above.

### Frozen scientific decisions

- A budget means generation **attempts**, not accepted conformers. Failed decoding or
  invalid/non-finite coordinates are recorded and are not replaced by top-up attempts.
- The index is consumed exactly as supplied. The generation pipeline does not expand,
  normalize, or select additional protonation states, tautomers, or stereoisomers.
- The SMILES is parsed with `removeHs=False`, so an explicit hydrogen already present
  in the input is retained. The pipeline never calls `AddHs` and does not invent new
  hydrogen coordinates.
- The generated coordinates are stored without geometry optimization, minimization,
  hydrogen placement, or energy-based selection.
- This campaign is Qwen-only. LOQI generation is outside its scope.

The materialized campaign embeds the exact SMILES and resolved ID from the hashed
source in its job manifests. Existing immutable manifests never observe later source
edits.

The planner derives strict rotatable-bond counts directly from each Qwen SMILES using
`rdMolDescriptors.CalcNumRotatableBonds(..., NumRotatableBondsOptions.Strict)` under
the modern stereo/explicit-H settings above:

| Strict rotatable bonds | Ligands | Qwen attempts per ligand | Total attempts |
|---:|---:|---:|---:|
| 0–2 | 243,885 | 10 | 2,438,850 |
| 3 | 218,893 | 100 | 21,889,300 |
| 4 | 266,345 | 800 | 213,076,000 |
| 5+ | 1,034,806 | 1,000 | 1,034,806,000 |
| **Total** | **1,763,929** | — | **1,272,210,150** |

The real campaign is already materialized at:

```text
/mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo
campaign.json SHA256 abdd7f7e039db0896a474090c7f42e57b75c87184754c7a20cd1f4cb3fb90630
```

It contains 66 immutable gzip job files and occupies 67 MB. The decomposition is
1/2/11/52 jobs for the 10/100/800/1,000-attempt tiers. No attempt-level manifest is
materialized.

## Generator identity

The runtime stages source from exact commit
`b83a5137c8769c7d250f616da323a4f8fc3282f2`, not from the current branch copy of
`scripts/b200_throughput`. It verifies the documented V22 file hashes, Qwen weight
SHA256 `d21a09fe...f75d2ca4d`, and decoder SHA256
`37e5aa88...1390b32` before writing a resolved runtime config.

The retained V22 settings include:

- vLLM 0.34.0, Torch 2.14.0, Qwen BF16, CoordToken FP32, and TF32 enabled;
- 2,048 active sequences, 4,096 batched tokens, and 2,048-token context;
- 60% vLLM memory reservation, prefix caching disabled;
- final-only async scheduling and the qualified allocation/sampler hooks;
- CoordToken CUDA graphs with batch size 256;
- temperature 1, top-p 1, top-k 50, and seed base 20261127.

Each B200 runs an independent complete model and decoder replica. There is no tensor
parallelism or cross-GPU token/coordinate copy.

The only production runtime exception is the last **5,254 unsaved molecules of job
65**, after its original allocation failed. The qualified recovery forwards native
stale asynchronous outputs instead of rejecting them and caps admission at one
1,000-attempt ligand. It does not change the molecule budget, seeds, model, sampler,
decoder or saved geometries. `SCHEDULER_RECOVERY.json` records the actual overlay
and grouping for every resumed rank; the 9,552-molecule prefix stays original V22.
See the validation timeline and immutable recovery manifest before interpreting
these shards. Never silently apply this exception to completed jobs or claim all
shards ran pristine unpatched V22.

V22 measured 1 million attempts in 486.391 seconds on four B200s including metadata
preparation. Ideal linear scaling of 1,272,210,150 attempts to eight B200s is 85.94
hours (3.58 days). Queueing, 66 allocation/model startups, rsync, and storage
backpressure make 4–6 elapsed days a safer operational expectation.

## Throughput grouping and the required pilot

Before using the production commands in this runbook, complete the staged four-B200
V22 replay and production-wrapper qualification in
[`final_qwen_generation_agent_handoff.md`](final_qwen_generation_agent_handoff.md).
The user has since delegated full production and recovery to the agent; that
handoff records the already queued first job and the live continuation rules. Completed four-GPU
qualification and its evidence are recorded in
[`final_qwen_generation_validation_20261130.md`](final_qwen_generation_validation_20261130.md).
The optional eight-B200 check below verifies the new node's hardware mapping.

The measured V22 run admitted two 1,000-attempt ligands together. Production retains
that 2,000-request shape while adapting to the tiered budgets:

| Attempts per ligand | Ligands admitted together | Requests |
|---:|---:|---:|
| 10 | 200 | 2,000 |
| 100 | 20 | 2,000 |
| 800 | 2 | 1,600 |
| 1,000 | 2 | 2,000 |

The 200- and 20-ligand grouping is a production extension, not part of the original
million-attempt timing. Both were qualified on four B200s with the actual v4 inputs;
see the validation report. Eight-GPU production adds independent replicas with the
same per-GPU settings.

Additional CPU-only preflight checked every frozen campaign row with the exact
staged V22 `core.topology(row)` function, modern RDKit stereo and explicit-H
preservation. All 1,763,929 inputs passed; this checks vocabulary support and exact
graph/stereo/charge/H/atom-order round trips, not generated-conformer quality.
It found a global maximum padded decoder width of 144 and at most 18 cached widths
per worker. Job 0 ranks 2–3 cover all 18 widths; its other ranks cover 17. The smaller
four-GPU tier-0 panel covered only 10–11 widths. Do not interpret the CPU shape
inventory as a GPU-memory qualification: every worker still runs the native model
and decoder memory preflight and enforces the free-VRAM floor before/during sampling.

## Storage and disk safety

The canonical output is not one SDF or NPZ per conformer. Every sealed shard contains:

```text
shard_jNNNN_rNN_NNNNN/
  shard.json
  checksums.sha256
  production_layout.json
  topologies.sdf
  coordinates.zarr/
  attempts.parquet
  ensembles.parquet
  failures.parquet
  token_streams/
    token_ids.npz
    index.parquet
```

`attempts.parquet` is authoritative. Coordinates are flat, uncompressed FP32 Zarr v2
atom rows with offsets in the attempt table. Each molecular graph appears once in
`topologies.sdf`. Every failed token stream is kept; successful raw tokens use a
deterministic 1-in-10,000 audit sample. Generator, attempt ID, seed, failure class,
atom count, coordinate slice, strict rotor count, budget, job, and worker are retained.
Failed attempts have null coordinate offsets/counts. An ensemble with zero accepted
conformers has `coordinate_start = null` and `coordinate_atom_rows = 0`; this is a
terminal recorded budget, not a request to regenerate or top up the ligand.

`topologies.sdf` is the connection table, not the generated-conformer store. For each
ligand it retains atom identity and order, bond endpoints and bond orders (including
the Kekule representation from which RDKit recovers aromaticity), formal charges,
isotopes, and the stereochemical information represented by the input isomeric SMILES.
It also carries `LIGAND_ID`, `CANONICAL_ISOMERIC_SMILES`, `GENERATOR`,
`ATOM_ORDER`, and `COORDINATE_ROLE` SD properties. Any 2D coordinates written by RDKit
are only a molecular depiction; `COORDINATE_ROLE` marks them as non-generated. The
generated 3D geometry lives only in `coordinates.zarr` and is joined to the topology
through `attempts.parquet` using `ligand_id`, `coordinate_offset`, and
`coordinate_count`. Thus a conventional per-conformer SDF can be reconstructed later
without duplicating the molecular graph billions of times in primary storage.

The writer checks each topology drawing by reading it back with modern RDKit stereo
perception and requiring the exact input atom order and isomeric structure. Unassigned
double-bond stereo stays unassigned. Deterministic drawing fallbacks handle macrocycle
and cage layouts; these affect only the topology's 2D depiction. Generated 3D arrays
never enter these drawing routines. `preflight_topologies.py` can check the complete
frozen index before GPU generation.

Shards target 1 GB, accounting for serialized topology records as well as attempts,
tokens and coordinates, and have an enforced actual on-disk maximum of 1.5 GB.
A shard is visible to transfer only after
all payloads are written, checksummed, validated, and atomically renamed. A crash can
lose at most the active unsealed shard and current request group; deterministic seeds
allow those ligands to be regenerated. `.partial` directories are never completion
evidence and are never transferred.

The preferred spool is `/mnt/fs1` (reported 80 GB free); `/mnt/fs2` (reported 40 GB)
is fallback and also holds code, model, caches, and control state. Eight concurrent
writers reserve 12 GB before admission. Consequently:

- fs1 is writable only while at least 32 GB is free (20 GB floor + 12 GB reserve);
- fs2 is writable only while at least 30 GB is free (18 GB floor + 12 GB reserve);
- generation waits up to 15 minutes for transfer/reclaim, then exits safely for retry.

Do not interpret the nominal 120 GB as disposable space. With the reported free
space, the safe combined transient output window is about 58 GB. The v4 Qwen cohort
has 28.27 explicit input atoms per molecule on average; after weighting by generation
budget it has 30.48 atoms per attempt. Coordinates alone are approximately 461.7 GB
at V22's 99.2301% parse/graph acceptance. Plan roughly 0.55–0.85 TB for the final
hybrid dataset, with a recommended 1 TB reserve at the durable destination. These
80/40 GB figures are the original planning snapshot, not current capacities: always
inspect live `df` output. The authorized live campaign started with the destination
reserve unmet and bounded source spooling available. External filesystem activity
subsequently restored about 2,291 GiB free on Weka by 06:47 UTC on 2026-12-01,
exceeding the full-run planning reserve on the original approved destination. This
is a live snapshot, not a reservation against other users. Keep all hard transfer/
source floors enforced and continue capacity checks; full durable completion still
requires all expected payloads, receipts and final audits, not merely enough space.

YSU pulls sealed shards from both spools every minute with rsync. It validates the
complete checksum manifest, atomically commits the destination shard, and sends a
receipt back to the source spool. Firebird reclaims a local shard only when that
receipt matches its `shard.json`, checksum-manifest hash, and ligand inventory. The
receipt remains the durable restart checkpoint after the local copy is deleted.
Transfers default to four parallel streams and lossless zstd wire compression; the stored
Zarr arrays remain uncompressed FP32. Set `CASF_OFFLOAD_PARALLEL_TRANSFERS` to change
the stream limit. Verify link throughput and destination free space before the main
run, since Firebird generation can outpace a congested SSH connection.

The pull command also checks destination headroom before each transfer pass and
before each new shard. `CASF_OFFLOAD_MINIMUM_FREE_BYTES` defaults to 32 GB, which
includes headroom for four concurrent shards of at most 1.5 GB each. When below this
floor, copying is deferred and the loop retries; no source receipt or deletion is
authorized for an unverified shard. This last-resort floor is not the campaign's 1 TB
capacity reserve. Other users can still consume shared space after a check.

## Prepare the campaign

The published campaign above is already complete. To reproduce it, use the pinned
RDKit release and all contract guards:

```bash
PYTHONPATH=src uv run --python 3.13 --isolated --no-project \
  --with rdkit==2026.9.2 python -m casf_benchmark.final_generation.campaign \
  --index /mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/generation_smiles_qwen_compatible.smi \
  --output /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo \
  --world-size 8 --max-attempts-per-job 20000000 \
  --index-version chembl34-parent-isomeric-explicit-encodable-stereo-v4 \
  --expected-sha256 dad7e67a62745b71065a9881614f860183be072d04b0ab54d80d90c11c54f91e \
  --expected-ligands 1763929 --required-id-prefix ch34_ \
  --required-rdkit-version 2026.09.2
```

The command refuses to overwrite a nonempty destination. Reuse the already frozen
campaign above unless the index or policy intentionally changes.

## Stage Firebird

Clone the `codex/final-generation` branch under `/mnt/fs2/casf-chembl34`, then copy
the 67 MB campaign directory there. Do not copy the 1.8 GB SQLite master index to
Firebird; the workers need only the planned job files.

```bash
rsync -a --partial --append-verify \
  /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo/ \
  FIREBIRD:/mnt/fs2/casf-chembl34/final-generation/campaign/
```

On Firebird:

```bash
cd /mnt/fs2/casf-chembl34/repos/casf-benchmark
git switch codex/final-generation
export CASF_REPO_ROOT="$PWD"
scripts/b200_final_generation/bootstrap_firebird.sh
```

Bootstrap reuses the measured V22 Python environment, installs only a pyarrow overlay
when needed, stages exact V22 source from Git history, rebuilds the environment-specific
metadata cache, verifies runtime versions, and hashes the model/decoder. For a new
machine without the measured environment, the complete alternative is:

```bash
cd envs/qwen-final
uv sync --frozen
export CASF_QWEN_PYTHON="$PWD/.venv/bin/python"
cd ../..
scripts/b200_final_generation/bootstrap_firebird.sh
```

The launcher reuses the qualified native caches under
`/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/cache`, including
FlashInfer and Torch extensions. Keep these caches on shared project storage.
To record a fresh verification of all 66 campaign files, runtime, model and mounts:

```bash
"$CASF_QWEN_PYTHON" scripts/b200_final_generation/preflight.py \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --output /mnt/fs2/casf-chembl34/final-generation/STAGING_RECEIPT.json
```

Set `CASF_QWEN_PYTHON` to the measured Python path above when it is not already
exported in the current shell.

If weights are absent, rsync or download them before bootstrap and set
`CASF_MODEL_PATH` and `CASF_DECODER_PATH`. Bootstrap will reject the wrong checkpoint;
in particular, it will not accept the older step-28320 model.

## Start continuous offload first

On YSU, in a checkout of the same branch:

```bash
export CASF_REPO_ROOT="$PWD"
export CASF_FIREBIRD_HOST='USER@FIREBIRD_HOST'
export CASF_FIREBIRD_IDENTITY='/absolute/path/to/firebird_key'
nohup deployment/final_generation/ysu_pull_loop.sh chembl34-qwen-v22-v4-pilot \
  > /mnt/weka/mbedrosian/firebird-artifacts/pilot-pull.out 2>&1 &
```

The destination defaults to
`/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final`; override
`CASF_OFFLOAD_DESTINATION` when the durable server path differs.

The live final-run pull loop now uses
`CASF_OFFLOAD_PARALLEL_TRANSFERS=8` with
`CASF_OFFLOAD_MINIMUM_FREE_BYTES=64000000000`. The former 16-stream override was
reduced after job 8's first 16-shard production burst encountered SSH connection
resets. Connection-admission saturation is suspected; the effective server limit
was not established and no SSH daemon setting was changed. The single replacement
loop started at 04:20 UTC on 2026-12-01 after its predecessor exited cleanly. Once
headroom returned, a complete 19-shard production pass copied 7,444,915,027 bytes
in 491.122 seconds (14.46 MiB/s average logical payload rate, including validation
and acknowledgments), without new SSH-reset errors. This is recorded in the final
run's `eight_stream_recovery_report.json`; it confirms the lower cap on real data.

Earlier short read-only SSH probes in both
4/8/16 and 16/8/4 order completed every stream and measured 3.03–3.27 MiB/s with
16 streams, versus 0.88–1.12 MiB/s with four. These are uncompressed model-slice
transport probes, not sustained production-shard throughput measurements, and did
not expose the real burst's admission failures. Eight maximum-sized in-flight shards
can consume 12 GB; retain the larger 64 GB floor despite the reduced stream count.
The script's conservative defaults remain four streams and a 32 GB floor; export
both overrides before restarting the production pull loop. Neither changes the
pinned generation code or output representation.

Before changing the pull-loop shell script itself, create its run directory's
`STOP_PULL` marker and wait for that loop to exit. Bash can read later parts of a
script lazily, so editing an active launcher can cause a parse error at shutdown.
Check the updated file with `bash -n`, remove the stop marker, then restart it with
the intended environment. Python transfer-module changes take effect on the next
pull process; do not start a second concurrent loop for the same run.

Require eight worker completion reports, but derive each job's expected shard list
from their `sealed_shards` fields. The 1 GB size target can split a worker's output
into multiple shards; job 8 produced sixteen. Finding eight receipts is not a general
completion criterion. Use the coverage and coordinate audits below.

The probe is reproducible with `scripts/b200_final_generation/benchmark_offload.py`:
pass `--host`, `--identity`, `--source` (the staged safetensors file), `--levels`,
`--mebibytes 4`, and `--output`. It reads/discards slices, retains only byte counts,
digests and timings, and never allocates a GPU or modifies the source.

## Optional eight-GPU hardware smoke test

On Firebird:

```bash
cd /mnt/fs2/casf-chembl34/repos/casf-benchmark
export CASF_MAX_LIGANDS_PER_WORKER=2
python scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-v4-pilot \
  --jobs 14
```

This smoke test generates 16,000 attempts and verifies the new eight-GPU node. The
four-tier scientific/storage qualification has already passed on four B200s. If the
smoke test is used, require:

1. `PILOT_COMPLETE.json` from all eight ranks;
2. no model/decoder/source hash or native vLLM guard failure;
3. no missing/duplicate terminal attempts and approximately the expected V22
   parse/graph acceptance (reference 99.2301%, interpreted with pilot uncertainty);
4. two ligands and 2,000 attempts per worker, with group size 2;
5. GPU memory above the 5% floor and no out-of-memory recovery;
6. at least one shard copied, verified, receipted, and reclaimed from each spool used;
7. measured output bytes/attempt and transfer rate compatible with the destination.

Do not reuse the pilot run ID for production.

## Launch and recover the full run

For the current live run, job 0 **10576_0 passed** and jobs **1–65 are already
submitted as array 10615** (`1-65%1`). Continue monitoring that array. Do not submit
another copy of job 0, repeat the handoff's already-executed continuation command,
or run the all-jobs command below as a duplicate submission. The all-jobs
command is for a genuinely new campaign run.

Start the YSU pull loop with the full run ID, then on Firebird:

```bash
unset CASF_MAX_LIGANDS_PER_WORKER
python scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-v4-final
```

This submits one Slurm array covering jobs 0–65 with a `%1` concurrency limit. A job
contains at most 20 million attempts. If task 27 fails, rerun only that task with the
same run ID, **after serializing it with any original array still active**. `%1` is
per array; a second retry array can otherwise run on another node and double GPU use.
The frozen launcher also starts a shared-spool reclaim loop per allocation. Its
validate/rename/delete sequence has no cross-process lock: **do not raise array
concurrency above one** without separately serializing and qualifying reclamation.
A temporary externally observed `%2` setting on 2026-12-02 produced cleanup
validation/deletion races; job 52 completed generation cleanly and job 53 continued
without inference errors. Future
starts were restored to `%1`; affected destination payloads must be checked in full,
not regenerated merely because a source path vanished during verified reclamation.
See `job-0052-cleanup_race_observation.json` and
`job-0053-concurrency_change_observation.json` in the production run directory.

If an external operator repeatedly changes the throttle, clarify the intended
GPU total rather than repeatedly overwriting their changes or cancelling healthy
work. Do not infer new resource authorization from a scheduler setting. Existing
jobs and their data can still be observed and verified without new submissions.
The launcher's supported `control/RUN_ID/reclaim-stop-SLURM_JOB_ID` file stops
only its background source-reclaim loop; inference and offload continue. Use the
actual numeric allocation ID. Startup removes that job's old marker, so apply it
only after the job has started. An in-flight receipt-checked sweep may finish before
the loop observes the marker. This is **not** a cross-process lock or permission to
enable parallel generation. With a verified source-space envelope and guards still
enabled, retaining source copies can safely defer cleanup until reclaimers are
quiescent. Run any later receipt-backed sweep as a single owner; never delete
unreceipted data or bypass checksum validation. Qualify a shared-cleanup serialization
change before intentionally supporting a parallel campaign.

The startup sweep begins before a late stop marker can be installed. A marker
therefore cannot guarantee that two initial sweeps never overlap. Jobs 56–57 showed
this again; full destination audits for the affected job-54/55 data and targeted
chunk hashes passed without regenerating anything. Preserve and acknowledge only
the exact investigated traceback blocks, not every error from an allocation. Any
new traceback, different error, failed state or stalled rank must still alert.

An auxiliary source watcher must rescan after observing all eight completion
reports: a final shard may seal between a directory snapshot and that observation.
Missing eager snapshots alone do not establish reclamation or data loss. The
preserved read-only watcher at `operator-controls/eager-source-audit.py` in the YSU
run directory now makes that final scan. Its recorded zero-GPU regression reproduced
the old miss and validated the new control flow. If source was already reclaimed,
reconcile returned receipts/tombstones and perform the full destination reader
audit instead of repeating molecular generation. This operator-only change did
not alter the pinned native checkout, model, seeds, budgets or output geometries.

Wait for the original array to finish, or hold its pending work and wait until no
original task is running before launching a retry:

```bash
python scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-v4-final --jobs 27
```

Workers derive completion from sealed local shards plus returned offload receipts and
skip completed ligands. They never overwrite a committed shard.

Keep the active generation checkout at the same commit throughout a run, including
selective job submissions and recovery. `run_manifest.json` records that source
commit and is immutable; pulling even a documentation-only commit into the active
checkout changes the manifest identity and is rejected. Inspect newer documentation
in a separate checkout. A code change during production requires an explicit
provenance/recovery decision, not an unrecorded hot update.

## Final coverage audit

For the initial production gate, use the same frozen campaign and add `--jobs 0`
to the audit command below. The report explicitly marks this as `selected_jobs`;
it requires all job-0 ligands and attempts without treating unstarted jobs as missing.
Subsequent completed jobs can be checked similarly. Never use `--jobs` for the final
campaign-wide completion check.

After the pull loop has drained every shard, copy the campaign directory to the audit
host and run:

```bash
PYTHONPATH=src python -m casf_benchmark.final_generation.audit \
  --campaign-root /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo \
  --destination-root /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final \
  --run-id chembl34-qwen-v22-v4-final \
  --output /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final/completion_audit.json
```

The audit uses compact ensemble tables to require every campaign ligand exactly once,
the correct budget/job/rank assignment, terminal success+failure counts equal to its
budget, exactly 1,272,210,150 total attempts, and a matching verified transfer receipt
for every shard.

For the standard-reader payload check as well as coverage, use the YSU-only command
below. It reuses the same frozen-campaign/receipt checks, verifies every payload
checksum, reads one bounded shard at a time through standard Zarr, and checks finite
float32 coordinates, exact ligand/attempt ordering, atom counts, success/failure
null masks, per-ligand success/failure summaries, and contiguous coordinate offsets/counts.
It does not modify data or
require successful-token capture. Zarr is an optional verification dependency, not
a dependency of the production generator's raw writer; the qualified YSU environment
uses Zarr 3.2.1 (`uv pip install --python .venv/bin/python zarr==3.2.1` if absent).

```bash
PYTHONPATH=src python -m casf_benchmark.final_generation.coordinate_audit \
  --campaign-root /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo \
  --destination-root /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final \
  --run-id chembl34-qwen-v22-v4-final \
  --output /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final/coordinate_audit.json
```

Use `--jobs` only for partial gates; omit it for final full-campaign verification.
The paired coverage report is written alongside the coordinate report with a
`-coverage.json` suffix. A failed payload check never writes a passing coordinate
report. Keep the live generation checkout pinned; run this newer verification code
only from the YSU checkout.

## Recovering a changed system Python build

On 2026-12-02, compute-node `/usr/bin/python3.12` changed from the qualified
August 31 build to a November 25 build. Both advertised Python 3.12.3 and the same
package versions, but the unchanged V22 cache correctly rejected the full build
string mismatch before sampling. Do not bypass that guard or regenerate the cache
and resolved config inside an existing immutable production run.

The qualified interpreter is now project-local:

```text
/mnt/fs2/casf-chembl34/final-generation/interpreter/cpython-3.12.3-e50d468e8b0adfb0/python3.12
SHA256: e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f
```

It was copied from the controller's retained August-build binary, verified, and
the project Qwen venv's `bin/python` symlink was atomically repointed to it.
The previous symlink is preserved as `bin/python.system-link-before-20261202`.
No system interpreter, packages, frozen source, model, cache or resolved config
was modified. Preserve this pinned binary when moving/restaging this environment;
do not replace its symlink with the node's unqualified system interpreter.

Recovery sequence:

1. Hold pending original campaign tasks. Inspect accounting, all failed logs and
   existing reports/shards before deciding which attempts actually need recovery.
2. On the **compute node**, compare `sys.prefix` and the complete `sys.version`
   with `runtime-v22/v22/package-distributions.json`. Controller-only checks are
   insufficient because its system interpreter may differ.
3. Restore the matching qualified interpreter only in this project's environment,
   preserving the old link. Do not change `/usr/bin/python3.12`. Verify the binary
   checksum, cache checksum, and the unchanged `during_tokenizer_import` guard
   on a CPU-only compute-node diagnostic. Then run `preflight.py` on that node to
   verify all frozen inputs, dependencies and clean native source.
4. Retry only one affected eight-GPU task initially, using the same campaign CSV,
   run ID and budgets. Preserve failed original logs/accounting. For this incident,
   tasks 39–42 failed before model construction and generated no output, so their
   retries are fresh, not top-ups or resampling of completed attempts.
5. After retry 39 passes, serialize retries 40–42, then release held originals
   43–65. `%1` is per array: do not release originals while an independent retry
   array can allocate another eight GPUs. Completion gates must record the actual
   successful retry Slurm IDs, not the failed original IDs.

Evidence: `interpreter-recovery-20261202.json`,
`interpreter-recovery-preflight.json`, `startup-failure-logs/`, and
`campaign-monitor-20261202.py` in the YSU run directory. The monitor's
`monitor-array-control.json` explicitly acknowledges the original startup failures
as pending recovery; it must continue reporting any new retry failure. This
environment restoration does not itself claim a new bitwise replay.

## Frozen verification inputs

The production run also preserves a portable frozen-input mirror in its YSU
`provenance/` directory. `input_bundle_validation.json` lists the exact copied
files, hashes and original locations. It includes the complete Qwen input, all
campaign files and resolved production config, but not the complete master index.
Final audits may point `--campaign-root` at the run's `provenance/campaign`; its
campaign/CSV hashes are identical to the live frozen campaign. This changes only
the verification input location, not generation or its index. Omit `--jobs` from
both final full-campaign audit commands.

## Full-sized corrupt partial transfers

After a full-disk interruption, a partial file can have the expected size but bad
contents. Rsync append mode does not replace already full-sized files; see the
[official append/append-verify documentation](https://download.samba.org/pub/rsync/rsync.1).
Size and timestamps are not integrity evidence.

The YSU-only puller retains its fast append-resume path, then validates every
payload checksum. If shard validation fails, it rechecks the destination floor
and makes **one** content-checksum retry, replacing append mode with `--checksum`.
It validates again before atomic publication or receipt creation. A second failure
propagates, and native source copies remain retained. No chunk deletion, checksum
override, model rerun, minimization or geometry modification is needed.

Keep the native generation checkout pinned to `64c7a1e4`; this repair is only in
the YSU transfer checkout. Stop the owned pull loop with `STOP_PULL`, let its
current pass and sleep finish, test/commit, remove that owned marker, then restart
exactly one loop with the unchanged eight streams and 64-GB floor. Do not edit a
live shell loop or run a second loop against the same partials.
