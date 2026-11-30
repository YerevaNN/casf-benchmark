# Final ChEMBL 34 Qwen generation runbook

## Frozen scope

This run generates unminimized Qwen/CoordToken conformers for the 1,780,588-ligand
ChEMBL 34 parent-level generation index. It does not choose a lowest-energy
conformer, optimize geometry, repair generated chemistry, or silently remove failed
attempts. The generator input is each row's `canonical_isomeric_smiles`, exposed to
the worker as `generator_prompt_smiles`.

The source index is:

```text
/mnt/weka/mbedrosian/data/chembl_34/generation_index_v1/generation_index.csv.gz
SHA256 a6d1d3a0f17deb9709c69245e9f9722db9b845b2765ea3091cbba729f9e66227
```

### Frozen scientific decisions

- A budget means generation **attempts**, not accepted conformers. Failed decoding or
  invalid/non-finite coordinates are recorded and are not replaced by top-up attempts.
- The index is consumed exactly as supplied. The generation pipeline does not expand,
  normalize, or select protonation states, tautomers, or stereoisomers.
- The SMILES is parsed with `removeHs=False`, so an explicit hydrogen already present
  in the input is retained. The pipeline never calls `AddHs` and does not invent new
  hydrogen coordinates.
- The generated coordinates are stored without geometry optimization, minimization,
  hydrogen placement, or energy-based selection.
- This campaign is Qwen-only. LOQI generation is outside its scope.

The materialized campaign embeds the SMILES from the hashed source index in its job
manifests. If the source index is replaced with a version containing more explicit
stereoisomers, create a new versioned campaign and record its new index and campaign
hashes; existing immutable manifests will not observe later index edits.

The budget is based on the index's strict RDKit rotatable-bond count:

| Strict rotatable bonds | Ligands | Qwen attempts per ligand | Total attempts |
|---:|---:|---:|---:|
| 0–2 | 247,921 | 10 | 2,479,210 |
| 3 | 221,180 | 100 | 22,118,000 |
| 4 | 268,631 | 800 | 214,904,800 |
| 5+ | 1,042,856 | 1,000 | 1,042,856,000 |
| **Total** | **1,780,588** | — | **1,282,358,010** |

The real campaign is already materialized at:

```text
/mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign
campaign.json SHA256 64c52a9da316c918c709f01c87ca020ba6264a882b401b9773a3b43b57451f25
```

It contains 67 immutable gzip job files and occupies 197 MB. The decomposition is
1/2/11/53 jobs for the 10/100/800/1,000-attempt tiers. No attempt-level manifest is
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

V22 measured 1 million attempts in 486.391 seconds on four B200s including metadata
preparation. Ideal linear scaling of 1,282,358,010 attempts to eight B200s is 86.63
hours (3.61 days). Queueing, 67 allocation/model startups, rsync, and storage
backpressure make 4–6 elapsed days a safer operational expectation.

## Throughput grouping and the required pilot

The measured V22 run admitted two 1,000-attempt ligands together. Production retains
that 2,000-request shape while adapting to the tiered budgets:

| Attempts per ligand | Ligands admitted together | Requests |
|---:|---:|---:|
| 10 | 200 | 2,000 |
| 100 | 20 | 2,000 |
| 800 | 2 | 1,600 |
| 1,000 | 2 | 2,000 |

The 200- and 20-ligand grouping is a production extension, not part of the original
million-attempt timing. Qualify it on the actual eight-B200 node before the full run.
Use 200 ligands per GPU from one job in each tier so every intended grouping is
exercised. The representative job IDs are 0, 1, 3, and 14.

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

Shards target 1 GB and cannot exceed 1.5 GB. A shard is visible to transfer only after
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
space, the safe combined transient output window is about 58 GB. Based on the index's
28.25 mean heavy atoms, coordinates alone are approximately 431 GB at V22's 99.23%
parse/graph acceptance. Plan roughly 0.5–0.8 TB for the final hybrid dataset and
verify at least 1 TB free at the durable destination before starting.

YSU pulls sealed shards from both spools every minute with rsync. It validates the
complete checksum manifest, atomically commits the destination shard, and sends a
receipt back to the source spool. Firebird reclaims a local shard only when that
receipt matches its `shard.json`, checksum-manifest hash, and ligand inventory. The
receipt remains the durable restart checkpoint after the local copy is deleted.

## Prepare the campaign

From this branch, with the normal development environment active:

```bash
PYTHONPATH=src python -m casf_benchmark.final_generation.campaign \
  --index /mnt/weka/mbedrosian/data/chembl_34/generation_index_v1/generation_index.csv.gz \
  --output /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign \
  --world-size 8 --max-attempts-per-job 20000000
```

The command refuses to overwrite a nonempty destination. Reuse the already frozen
campaign above unless the index or policy intentionally changes.

## Stage Firebird

Clone the `codex/final-generation` branch under `/mnt/fs2/casf-chembl34`, then copy
the 197 MB campaign directory there. Do not copy the 1.8 GB SQLite index to Firebird;
the workers need only the planned job files.

```bash
rsync -a --partial --append-verify \
  /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign/ \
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

If weights are absent, rsync or download them before bootstrap and set
`CASF_MODEL_PATH` and `CASF_DECODER_PATH`. Bootstrap will reject the wrong checkpoint;
in particular, it will not accept the older step-28320 model.

## Start continuous offload first

On YSU, in a checkout of the same branch:

```bash
export CASF_REPO_ROOT="$PWD"
export CASF_FIREBIRD_HOST='USER@FIREBIRD_HOST'
export CASF_FIREBIRD_IDENTITY='/absolute/path/to/firebird_key'
nohup deployment/final_generation/ysu_pull_loop.sh chembl34-qwen-v22-pilot \
  > /mnt/weka/mbedrosian/firebird-artifacts/pilot-pull.out 2>&1 &
```

The destination defaults to
`/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final`; override
`CASF_OFFLOAD_DESTINATION` when the durable server path differs.

## Run and accept the pilot

On Firebird:

```bash
cd /mnt/fs2/casf-chembl34/repos/casf-benchmark
export CASF_MAX_LIGANDS_PER_WORKER=200
python scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-pilot \
  --jobs '0,1,3,14'
```

The Slurm array concurrency is `%1`, so only one eight-GPU allocation writes at a
time. Before the full run, require:

1. `PILOT_COMPLETE.json` from all eight ranks for all four jobs;
2. no model/decoder/source hash or native vLLM guard failure;
3. no missing/duplicate terminal attempts and approximately the expected V22
   parse/graph acceptance (reference 99.2301%, interpreted with pilot uncertainty);
4. the intended group sizes 200/20/2/2 in worker reports;
5. GPU memory above the 5% floor and no out-of-memory recovery;
6. at least one shard copied, verified, receipted, and reclaimed from each spool used;
7. measured output bytes/attempt and transfer rate compatible with the destination.

Do not reuse the pilot run ID for production.

## Launch and recover the full run

Start the YSU pull loop with the full run ID, then on Firebird:

```bash
unset CASF_MAX_LIGANDS_PER_WORKER
python scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-final
```

This submits one Slurm array covering jobs 0–66 with a `%1` concurrency limit. A job
contains at most 20 million attempts. If task 27 fails, rerun only that task with the
same run ID:

```bash
python scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-final --jobs 27
```

Workers derive completion from sealed local shards plus returned offload receipts and
skip completed ligands. They never overwrite a committed shard.

## Final coverage audit

After the pull loop has drained every shard, copy the campaign directory to the audit
host and run:

```bash
PYTHONPATH=src python -m casf_benchmark.final_generation.audit \
  --campaign-root /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign \
  --destination-root /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final \
  --run-id chembl34-qwen-v22-final \
  --output /mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-final/completion_audit.json
```

The audit uses compact ensemble tables to require every campaign ligand exactly once,
the correct budget/job/rank assignment, terminal success+failure counts equal to its
budget, exactly 1,282,358,010 total attempts, and a matching verified transfer receipt
for every shard.
