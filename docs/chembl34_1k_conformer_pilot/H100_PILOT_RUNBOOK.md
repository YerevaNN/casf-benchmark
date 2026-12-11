# H100 inference pilot runbook

Status: active optimization campaign. The completed initial screens are tied to
commit `bcd3d36e15bb60639b13c2a6f725d3024f6a3b13`. Later runs must record the exact
commit installed in their locked environments. Do not reinterpret a failed shard
as a successful smoke or associate a report with a different source commit.

## Fixed paths and hashes

```bash
export CASF_REPO_ROOT=/home/mbedrosian/.codex/worktrees/79d1/casf-benchmark-chembl34-pilot
export CASF_DATA_ROOT=/mnt/weka/mbedrosian/data/chembl34_conformer_pilot
export CASF_ENV_ROOT=$CASF_DATA_ROOT/uv-envs
export CASF_ARTIFACT_ROOT=$CASF_DATA_ROOT/artifact_bundles/chembl34_inference_v1
export UV_CACHE_DIR=$CASF_DATA_ROOT/uv-cache
```

The portable artifact tree is 6,246,416,777 bytes. Its artifact-manifest content
hash is `db56e885b8367a1cfb4e6d2000292171e23756eedfd81212bb6c341d1cb2a72e`;
the committed JSON file hash is
`63942d3168769b7a1e4778053362aab53e099b59a7e6e9911faf975d3c4e6608`.
The ceiling workload hash is
`91154c9195a3472ebcfacaba6cbdabe06e0a005469b0578fac419ba6fccff0f2`.

## Recreate the locked environments

The lock producer and required runtime are `uv 0.11.3`.

```bash
cd "$CASF_REPO_ROOT"
for env_name in qwen-hf qwen-vllm loqi; do
  UV_PROJECT_ENVIRONMENT="$CASF_ENV_ROOT/$env_name" \
    uv sync --project "envs/$env_name" --frozen --no-dev
done
for env_name in qwen-hf qwen-vllm loqi; do
  uv pip install \
    --python "$CASF_ENV_ROOT/$env_name/bin/python" \
    --reinstall --no-deps "$CASF_REPO_ROOT"
done
for env_name in qwen-hf qwen-vllm; do
  uv pip install \
    --python "$CASF_ENV_ROOT/$env_name/bin/python" \
    --no-deps \
    "$CASF_ARTIFACT_ROOT/sources/casf_molgen3d_inference-0.1.0+8c5bb570-py3-none-any.whl"
done
```

An existing environment can otherwise retain a cached wheel of the unchanged
`casf-benchmark` package version, so the second loop binds the installed code to
the checked-out commit. `uv sync` also deliberately removes the separately staged
minimal 3DMolGen wheel, so the final loop is required after every sync. Benchmarks
refuse to run when the installed and repository Python-source hashes differ. No
mutable 3DMolGen or LoQI checkout is added to `PYTHONPATH`.

## Verify artifacts and materialized workloads

```bash
cd "$CASF_REPO_ROOT"
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" verify-artifacts \
  --manifest deployment/artifact_manifests/chembl34_inference_artifacts_v1.json \
  --artifact-root "$CASF_ARTIFACT_ROOT"
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" project-workload \
  --workload data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" project-workload \
  --workload data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv
```

## One-GPU preflight and smoke

The preflight loads the resident model and runs one decoded attempt. The following
smoke then writes and independently validates an immutable shard.

```bash
mkdir -p "$CASF_DATA_ROOT/runs/locked_env_smoke" "$CASF_DATA_ROOT/logs/locked_env_smoke"
sbatch --parsable \
  --output="$CASF_DATA_ROOT/logs/locked_env_smoke/qwen_hf_%j.out" \
  --error="$CASF_DATA_ROOT/logs/locked_env_smoke/qwen_hf_%j.err" \
  --export=ALL,CASF_REPO_ROOT="$CASF_REPO_ROOT",CASF_ENV_ROOT="$CASF_ENV_ROOT",CASF_ENV_NAME=qwen-hf,CASF_ARTIFACT_ROOT="$CASF_ARTIFACT_ROOT",CASF_OUTPUT_ROOT="$CASF_DATA_ROOT/runs/locked_env_smoke",CASF_METHOD=qwen_1p7b_fsq,CASF_RUN_ID=h100-qwen-hf-smoke-v2,CASF_SMOKE_ATTEMPTS=1 \
  scripts/inference_one_gpu_smoke.sbatch

sbatch --parsable \
  --output="$CASF_DATA_ROOT/logs/locked_env_smoke/loqi_%j.out" \
  --error="$CASF_DATA_ROOT/logs/locked_env_smoke/loqi_%j.err" \
  --export=ALL,CASF_REPO_ROOT="$CASF_REPO_ROOT",CASF_ENV_ROOT="$CASF_ENV_ROOT",CASF_ENV_NAME=loqi,CASF_ARTIFACT_ROOT="$CASF_ARTIFACT_ROOT",CASF_OUTPUT_ROOT="$CASF_DATA_ROOT/runs/locked_env_smoke",CASF_METHOD=loqi,CASF_RUN_ID=h100-loqi-smoke-v3,CASF_SMOKE_ATTEMPTS=1 \
  scripts/inference_one_gpu_smoke.sbatch
```

## Optimization campaign

Raw reports and logs stay outside Git:

```bash
export CASF_BENCHMARK_ROOT=$CASF_DATA_ROOT/benchmarks/h100_matrix_v1
export CASF_WORKLOAD=$CASF_REPO_ROOT/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv
mkdir -p "$CASF_BENCHMARK_ROOT" "$CASF_DATA_ROOT/logs/h100_matrix_v1"
```

Every invocation uses `scripts/inference_benchmark.sbatch` and a unique
`CASF_CONFIG_ID`. Screening target indexes are 532 (small/simple), 11 (median),
56 (large/flexible), and 31 (largest explicit-H atom count and macrocycle). The
required continuation budgets are 192 and 750. Finalists use all four targets and
three steady-state repetitions.

The report ranking field is `summary.valid_sets_per_node_second`; token throughput
alone is not a selection metric. A report with zero successes remains a rejected
candidate, not a completed smoke.

Qwen screening dimensions:

- HF eager and HF static/compiled, request shapes `repeated_prompts` and
  `single_prompt_n`;
- vLLM 0.34.0 with token-ID input, custom-tokenizer output decode, and measured
  `cached_prompt_tokens`;
- active sequences 256, 512, and 768, with 1,024 attempted only after memory
  headroom is demonstrated;
- saved-stream FSQ replay at 128, 256, 512, and the full continuation count.

LoQI screening dimensions:

- reference batch 512, 768, and 1,024 with cap 2,048;
- invariant graph reuse versus rebuilt graphs;
- eager, compiled denoising, and CUDA graphs where supported;
- float32 baseline; BF16/FP16 retain separate run IDs and require geometry,
  validity, and diversity checks.

### Qwen/FSQ two-GPU placement

Run the replicated, split pinned-host, and split peer-transfer candidates under
one two-H100 allocation. The split reports are charged two GPU-seconds per wall
second. The launcher refuses to run if Slurm exposes fewer GPUs than the report
declares, and the comparison refuses mismatched commits, locks, artifacts,
workloads, targets, budgets, or repetitions.

```bash
export CASF_BENCHMARK_ROOT=$CASF_DATA_ROOT/benchmarks/h100_qwen_layout_v1
export CASF_WORKLOAD=$CASF_REPO_ROOT/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv
export CASF_TARGET_INDEXES=11
export CASF_ATTEMPTS=750
export CASF_REPETITIONS=3
export CASF_WARMUP_TARGET_INDEX=532
export CASF_LAYOUT_ID_PREFIX=qwen-layout-median-r3-v1
sbatch --parsable --export=ALL \
  --output="$CASF_DATA_ROOT/logs/qwen_layout_%j.out" \
  --error="$CASF_DATA_ROOT/logs/qwen_layout_%j.err" \
  "$CASF_REPO_ROOT/scripts/inference_qwen_layout_validation.sbatch"
```

The immutable comparison is written to
`$CASF_BENCHMARK_ROOT/qwen-layout-median-r3-v1-comparison.json`. A split layout
wins only when its valid-set rate exceeds both the two concurrently running
sequential replicas and the two concurrently running co-resident double-buffer
workers after transfer, validation, checksum, compression, and storage time. The
double-buffer workers overlap the next vLLM chunk with FSQ decoding of the current
chunk while preserving method-local attempt order. Transfer metrics include mode,
bytes, elapsed time, peer-access capability, and peak memory on both logical
devices.

Run the surviving replicated sequential and double-buffer candidates across the
frozen small, median, and macrocycle stress targets at both required continuation
budgets. Every candidate gets a separate run ID and three steady-state
repetitions; cold load and warmup remain separate from end-to-end shard timings.

```bash
export CASF_BENCHMARK_ROOT=$CASF_DATA_ROOT/benchmarks/h100_qwen_finalists_v1
export CASF_TARGET_INDEXES=532,11,31
export CASF_REPETITIONS=3
export CASF_WARMUP_TARGET_INDEX=532
export CASF_FINALIST_ID_PREFIX=qwen-finalists-r3-v1
sbatch --parsable --export=ALL \
  --output="$CASF_DATA_ROOT/logs/qwen_finalists_%j.out" \
  --error="$CASF_DATA_ROOT/logs/qwen_finalists_%j.err" \
  "$CASF_REPO_ROOT/scripts/inference_qwen_finalist_validation.sbatch"
```

The four report directories are suffixed `sequential-n192`, `sequential-n750`,
`double-buffer-n192`, and `double-buffer-n750`. Selection still waits for the
same-allocation layout result; this job supplies descriptor-stratified correctness,
memory headroom, and three-repetition rates for both replicated finalists.

Monitor without parsing model logs:

```bash
squeue -u "$USER" -o '%.18i %.24j %.2t %.10M %.20R'
find "$CASF_BENCHMARK_ROOT" -name benchmark.json -print
```

Measure LoQI's independent two-GPU scaling in one allocation. The standalone and
two concurrent workers use the same small, median, and stress targets with three
repetitions. The comparison passes only when concurrent valid sets per GPU-second
retain at least 90% of the standalone rate.

```bash
export CASF_BENCHMARK_ROOT=$CASF_DATA_ROOT/benchmarks/h100_loqi_scaling_v1
export CASF_TARGET_INDEXES=532,11,31
export CASF_ATTEMPTS=250
export CASF_REPETITIONS=3
export CASF_WARMUP_TARGET_INDEX=532
export CASF_SCALING_ID_PREFIX=loqi-scaling-r3-v1
sbatch --parsable --export=ALL \
  --output="$CASF_DATA_ROOT/logs/loqi_scaling_%j.out" \
  --error="$CASF_DATA_ROOT/logs/loqi_scaling_%j.err" \
  "$CASF_REPO_ROOT/scripts/inference_loqi_scaling_validation.sbatch"
```

The immutable comparison is
`$CASF_BENCHMARK_ROOT/loqi-scaling-r3-v1-comparison.json` and records both
aggregate two-GPU throughput and valid sets per two-GPU node-second.

Run the frozen stress workload separately for memory evidence. Index 24 has the
maximum 26 rotatable bonds; index 28 is a 154-explicit-atom macrocycle with the
longest stress prompt. The known-good primary target 532 warms both stacks and is
recorded with its independent workload checksum; it is not part of the timed
stress result.

```bash
export CASF_BENCHMARK_ROOT=$CASF_DATA_ROOT/benchmarks/h100_frozen_stress_v1
export CASF_STRESS_ID_PREFIX=frozen-stress-v1
sbatch --parsable --export=ALL \
  --output="$CASF_DATA_ROOT/logs/frozen_stress_%j.out" \
  --error="$CASF_DATA_ROOT/logs/frozen_stress_%j.err" \
  "$CASF_REPO_ROOT/scripts/inference_stress_memory_validation.sbatch"
```

The job measures the sequential and co-resident double-buffer Qwen finalists at
750 attempts and the FP32 LoQI finalist at 250 attempts. It is a one-repetition
memory-headroom gate; throughput selection continues to use the three-repetition
descriptor-stratified primary jobs.

Compare the canonical zlib level-1 shard with the comparison-only columnar NPZ
using identical attempt records and coordinate arrays. The command measures size,
write/compression time, checksum time, read/decompression time, and bitwise reader
equivalence. NPZ is not a production candidate unless it also gains a bounded
incremental writer.

```bash
casf-inference benchmark-storage \
  --shard "$CASF_BENCHMARK_ROOT/qwen-layout-median-r3-v1-replica-0/shards/target_0011_rep_00" \
  --alternative-output "$CASF_DATA_ROOT/storage_bench/qwen_target_0011.columnar.npz" \
  --repetitions 3 \
  --output "$CASF_DATA_ROOT/storage_bench/qwen_target_0011.json"
```

## Two-H100 mixed validation and restart

This launcher first runs one shard per method and exits both resident processes.
It then freezes those real shards into a transfer batch, interrupts the local
rehearsal transfer after one copied file, proves the local shards remain, resumes
the persisted batch, and validates the receipt before deletion. Finally it restarts
both model workers to drain the same checksummed queues under continuous offload.

```bash
export CASF_QUEUE_ROOT=$CASF_DATA_ROOT/mixed_validation/queue
export CASF_LOCAL_SPOOL=$CASF_DATA_ROOT/mixed_validation/spool
export CASF_TEST_OFFLOAD_ROOT=$CASF_DATA_ROOT/mixed_validation/received
export CASF_RUN_ID=h100-mixed-tiered-v1
export CASF_QWEN_ENV_NAME=qwen-vllm
export CASF_QWEN_CONFIG=$CASF_REPO_ROOT/deployment/configs/qwen_vllm_candidate_v1.yaml
export CASF_LOQI_CONFIG=$CASF_REPO_ROOT/deployment/configs/loqi_candidate_v1.yaml
sbatch --parsable --export=ALL scripts/inference_two_gpu_validation.sbatch
```

After the job:

```bash
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" queue-status \
  --queue "$CASF_QUEUE_ROOT" --require-complete
find "$CASF_TEST_OFFLOAD_ROOT/$CASF_RUN_ID/batches" -name COMPLETE -print
find "$CASF_LOCAL_SPOOL/.offload/batches" -name receipt.json -print
```

## Full 1,000-target ceiling pilot

Launch the frozen 750-Qwen/250-LoQI workload only after the finalist report has
confirmed the selected configs. The two workers begin with one resident method
each; after one queue drains, a worker may unload its model, validate the other
model, record the role change, and help drain the remaining queue. The explicit
attempt cap keeps pilot shards bounded even though the production sizing policy
targets larger 1-5 GB transfer objects.

```bash
: "${CASF_OFFLOAD_SSH_DESTINATION:?set the approved home-server SSH destination}"
: "${CASF_OFFLOAD_REMOTE_BASE:?set the approved home-server staging root}"
export CASF_RUN_ID=h100-ceiling-750qwen-250loqi-v1
export CASF_WORKLOAD=$CASF_REPO_ROOT/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv
export CASF_QUEUE_ROOT=$CASF_DATA_ROOT/ceiling_pilot/$CASF_RUN_ID/queue
export CASF_LOCAL_SPOOL=$CASF_DATA_ROOT/ceiling_pilot/$CASF_RUN_ID/spool
export CASF_OFFLOAD_REMOTE_RUN_ROOT=$CASF_OFFLOAD_REMOTE_BASE/$CASF_RUN_ID
export CASF_QWEN_ENV_NAME=qwen-vllm
export CASF_QWEN_CONFIG=$CASF_REPO_ROOT/deployment/configs/qwen_vllm_candidate_v1.yaml
export CASF_LOQI_CONFIG=$CASF_REPO_ROOT/deployment/configs/loqi_candidate_v1.yaml
export CASF_QWEN_WORKERS=1
export CASF_MAX_ITEMS_PER_SHARD=100
export CASF_MAX_ATTEMPTS_PER_SHARD=25000
export CASF_JOB_ID=$(sbatch --parsable --export=ALL \
  --output="$CASF_DATA_ROOT/logs/ceiling_%j.out" \
  --error="$CASF_DATA_ROOT/logs/ceiling_%j.err" \
  "$CASF_REPO_ROOT/scripts/inference_two_gpu_ceiling_pilot.sbatch")
```

After every shard has a verified remote receipt, expose the received run tree as
`CASF_RECEIVED_RUN_ROOT` and run the bounded deterministic-prefix analysis. Both
method arguments intentionally point at the same mixed run tree; the reader
validates and selects the declared method independently.

```bash
: "${CASF_RECEIVED_RUN_ROOT:?set the verified received run tree}"
mkdir -p "$CASF_DATA_ROOT/analysis/ceiling_v1"
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" queue-status \
  --queue "$CASF_QUEUE_ROOT" --require-complete
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" analyze-prefixes \
  --ceiling-workload "$CASF_WORKLOAD" \
  --tiered-workload "$CASF_REPO_ROOT/data/pilot/chembl34_v1/workload_primary_tiered_v1.csv" \
  --qwen-root "$CASF_RECEIVED_RUN_ROOT" \
  --loqi-root "$CASF_RECEIVED_RUN_ROOT" \
  --run-id "$CASF_RUN_ID" \
  --output "$CASF_DATA_ROOT/analysis/ceiling_v1/summary.json" \
  --details-output "$CASF_DATA_ROOT/analysis/ceiling_v1/per_target.json"
```

If `plateau_assessment.calibration_required` is true, run only the reported
checksummed calibration subset at 1,000 attempts per method. Do not expand the
main ceiling workload.

## Safe shutdown and recovery

The ceiling launcher receives `USR1` ten minutes before its time limit. For an
operator-requested stop, signal the batch shell without cancelling the allocation:

```bash
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" spool-status \
  --config deployment/configs/offload_100gb_v1.yaml \
  --spool "$CASF_LOCAL_SPOOL"
scancel --signal=USR1 "$CASF_JOB_ID"
squeue -j "$CASF_JOB_ID"
```

The signal handler stops generation, releases all stopped-worker leases, stops
continuous transfer, and drains verified completed shards before exiting. Wait
for `status: drained` in the job log. Re-submit the same run ID, queue root, and
spool. Finalized but unacknowledged shards are validated and acknowledged without
regenerating their attempts; incomplete `.partial` shards are never treated as
complete.

