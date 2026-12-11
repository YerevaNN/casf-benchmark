# GB200 bootstrap and production runbook

Status: deployment procedure implemented but not release-ready. The immutable
release commit/tag, reachable Git remote, selected generator configurations, and
site SSH destination remain gates. GB200 HBM is treated as eight independent
per-GPU allocations; batch candidates are retuned on one GPU per method.

## Site variables

The operator sets these once. They are deliberately absent from Git:

```bash
export CASF_RELEASE_REMOTE_URL
export CASF_RELEASE_REMOTE_NAME
export CASF_RELEASE_REF
export CASF_ARTIFACT_SOURCE
export CASF_OFFLOAD_SSH_DESTINATION
export CASF_OFFLOAD_REMOTE_BASE
export CASF_NODE_ROOT=$PWD/casf-inference
export CASF_REPO_ROOT=$CASF_NODE_ROOT/repo
export CASF_ENV_ROOT=$CASF_NODE_ROOT/envs
export CASF_ARTIFACT_ROOT=$CASF_NODE_ROOT/artifacts/chembl34_inference_v1
export CASF_LOCAL_SPOOL=$CASF_NODE_ROOT/spool
export CASF_QUEUE_ROOT=$CASF_NODE_ROOT/queue
export CASF_SHARD_SIZING_CONFIG=$CASF_REPO_ROOT/deployment/configs/shard_sizing_1gb_v1.yaml
export UV_CACHE_DIR=$CASF_NODE_ROOT/uv-cache
```

`CASF_RELEASE_REMOTE_URL` must be either the reviewed `origin` or `personal`
remote selected before release; it must not be guessed on the GB200 node.
`CASF_RELEASE_REMOTE_NAME` is the corresponding literal name (`origin` or
`personal`) recorded in the release manifest.
`CASF_ARTIFACT_SOURCE` is a verified local path or
`user@host:/absolute/path/to/chembl34_inference_v1`.

## Release assembly and rehearsal on the H100 system

Run this only from the clean, reviewed release commit after the remote choice is
confirmed. The default `copy` mode creates an independent artifact tree; local
`hardlink` mode is available only for a space-efficient draft rehearsal.

```bash
export CASF_RELEASE_ROOT=/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/releases/chembl34_inference_v1
export CASF_RELEASE_REF=codex/tiered-inference-deployment
: "${CASF_PRODUCTION_POPULATION:?set the selected NAME=COUNT}"
: "${CASF_PRODUCTION_WORKLOAD:?set the frozen selected-population workload}"

casf-inference build-release \
  --repo-root "$CASF_REPO_ROOT" \
  --artifact-root /mnt/weka/mbedrosian/data/chembl34_conformer_pilot/artifact_bundles/chembl34_inference_v1 \
  --artifact-manifest "$CASF_REPO_ROOT/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --inventory "$CASF_REPO_ROOT/deployment/release_inventory_v1.yaml" \
  --output "$CASF_RELEASE_ROOT" \
  --remote-name "$CASF_RELEASE_REMOTE_NAME" \
  --release-ref "$CASF_RELEASE_REF" --uv-version 0.11.3 \
  --production-population "$CASF_PRODUCTION_POPULATION" \
  --production-workload "$CASF_PRODUCTION_WORKLOAD"
casf-inference verify-release --release-root "$CASF_RELEASE_ROOT"
casf-inference rehearse-release-source --release-root "$CASF_RELEASE_ROOT" \
  --destination /tmp/casf-release-source-rehearsal/repo
```

The first rehearsal proves the bundle can produce a clean checkout without
network access. The full locked-environment, artifact, model, decoder, smoke, and
verified local-offload rehearsal runs on one H100. It clears `PYTHONPATH` and user
site packages, unsets every historical artifact-source environment variable, and
fails if either installed inference stack resolves from the mutable 3DMolGen or
LoQI development tree:

```bash
export CASF_REHEARSAL_ROOT=/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/rehearsals/release-v1
export CASF_UV_BINARY=uv
sbatch --parsable --export=ALL \
  "$CASF_REPO_ROOT/scripts/inference_release_rehearsal.sbatch"
```

`release_manifest.json` remains marked draft until the population choice, H100
runtime gates, remote push, and full ceiling evidence are complete.

## 1. Clone the immutable release

```bash
mkdir -p "$CASF_NODE_ROOT"
git clone --filter=blob:none "$CASF_RELEASE_REMOTE_URL" "$CASF_REPO_ROOT"
git -C "$CASF_REPO_ROOT" checkout --detach "$CASF_RELEASE_REF"
git -C "$CASF_REPO_ROOT" status --short
git -C "$CASF_REPO_ROOT" rev-parse HEAD
```

The last two commands must show a clean checkout and the commit recorded by the
release manifest.

## 2. Install frozen environments

Install `uv 0.11.3`, then run:

```bash
cd "$CASF_REPO_ROOT"
for env_name in qwen-hf qwen-vllm loqi; do
  UV_PROJECT_ENVIRONMENT="$CASF_ENV_ROOT/$env_name" \
    uv sync --project "envs/$env_name" --frozen --no-dev
done
for env_name in qwen-hf qwen-vllm loqi; do
  uv pip install --python "$CASF_ENV_ROOT/$env_name/bin/python" \
    --reinstall --no-deps "$CASF_REPO_ROOT"
done
```

This is the tested online path. If the GB200 site has no package internet, stop:
the release is not ready for that site until a wheelhouse or compatible container
has been built and rehearsed against its driver. Do not relax the locks or accept a
CPU PyTorch wheel.

The explicit root-package reinstall prevents an existing environment from reusing
a wheel built from a different checkout with the same package version. Benchmark
execution independently compares the installed and repository Python-source hashes.

The three sync and forced-reinstall commands were rehearsed from a clean local
`--no-local` clone at commit `dc15f6bfc` with `uv 0.11.3`. All dependency checks,
isolated Qwen/3DMolGen imports, vLLM import, and LoQI/PyG extension imports passed.
That login process had no visible CUDA device, so the forward/decode/sample gates
remain part of the H100 release rehearsal. Exact versions and lock hashes are in
`deployment/rehearsals/clean_clone_install_dc15f6bfc.summary.json`.

## 3. Stage and verify artifacts

Use any installed inference command to stage the portable bundle. The staging
implementation uses resumable rsync without compression and verifies the committed
manifest afterward.

```bash
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" stage-artifacts \
  --mode rsync \
  --manifest "$CASF_REPO_ROOT/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --source-root "$CASF_ARTIFACT_SOURCE" \
  --artifact-root "$CASF_ARTIFACT_ROOT"
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" verify-artifacts \
  --manifest "$CASF_REPO_ROOT/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "$CASF_ARTIFACT_ROOT"
```

Install the separately staged minimal 3DMolGen wheel after each Qwen environment
sync:

```bash
for env_name in qwen-hf qwen-vllm; do
  uv pip install --python "$CASF_ENV_ROOT/$env_name/bin/python" --no-deps \
    "$CASF_ARTIFACT_ROOT/sources/casf_molgen3d_inference-0.1.0+8c5bb570-py3-none-any.whl"
done
```

Registry mode is disabled until an authorized immutable repository and revision
are supplied. Private checkpoints must not be uploaded without explicit approval.

## 4. Hardware, model, decoder, disk, and SSH preflight

```bash
mkdir -p "$CASF_LOCAL_SPOOL"
export CASF_WORKLOAD=$CASF_REPO_ROOT/data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv
export CASF_QWEN_ENV_NAME=qwen-vllm
export CASF_QWEN_CONFIG=$CASF_REPO_ROOT/deployment/configs/qwen_vllm_candidate_v1.yaml
export CASF_LOQI_CONFIG=$CASF_REPO_ROOT/deployment/configs/loqi_candidate_v1.yaml

"$CASF_ENV_ROOT/$CASF_QWEN_ENV_NAME/bin/casf-inference" preflight \
  --method qwen_1p7b_fsq \
  --artifact-manifest "$CASF_REPO_ROOT/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "$CASF_ARTIFACT_ROOT" --workload "$CASF_WORKLOAD" \
  --lock-file "$CASF_REPO_ROOT/envs/$CASF_QWEN_ENV_NAME/uv.lock" \
  --generator-config "$CASF_QWEN_CONFIG" --spool "$CASF_LOCAL_SPOOL" \
  --ssh-destination "$CASF_OFFLOAD_SSH_DESTINATION"

"$CASF_ENV_ROOT/loqi/bin/casf-inference" preflight \
  --method loqi \
  --artifact-manifest "$CASF_REPO_ROOT/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "$CASF_ARTIFACT_ROOT" --workload "$CASF_WORKLOAD" \
  --lock-file "$CASF_REPO_ROOT/envs/loqi/uv.lock" \
  --generator-config "$CASF_LOQI_CONFIG" --spool "$CASF_LOCAL_SPOOL" \
  --ssh-destination "$CASF_OFFLOAD_SSH_DESTINATION"
```

Each command imports custom operators, loads its resident model, and completes one
valid decoded attempt. Qwen additionally proves the custom stop token and FSQ
decoder contract.

## 5. One-target smoke for both methods

```bash
export CASF_OUTPUT_ROOT=$CASF_LOCAL_SPOOL/smoke
CASF_METHOD=qwen_1p7b_fsq CASF_ENV_NAME="$CASF_QWEN_ENV_NAME" \
CASF_GENERATOR_CONFIG="$CASF_QWEN_CONFIG" CASF_RUN_ID=gb200-qwen-smoke \
sbatch --export=ALL "$CASF_REPO_ROOT/scripts/inference_one_gpu_smoke.sbatch"

CASF_METHOD=loqi CASF_ENV_NAME=loqi \
CASF_GENERATOR_CONFIG="$CASF_LOQI_CONFIG" CASF_RUN_ID=gb200-loqi-smoke \
sbatch --export=ALL "$CASF_REPO_ROOT/scripts/inference_one_gpu_smoke.sbatch"
```

Both Slurm jobs must return nonzero if no valid coordinates are produced.

## 6. Retune only declared one-GPU candidates

Start from the selected H100 configuration. On one GB200, test Qwen active
sequences 256, 512, 768, then 1,024 only with safe HBM headroom. On another GB200,
test LoQI reference batches 512, 768, 1,024, and 1,536 only after a safe run. Keep
every candidate under a distinct `CASF_CONFIG_ID`; select by valid decoded
coordinates per node-second, not generated tokens per second.

## 7. Short mixed eight-GPU test

Use the tiered smoke workload and a run-specific remote path:

```bash
export CASF_RUN_ID=gb200-mixed-smoke-v1
export CASF_WORKLOAD=$CASF_REPO_ROOT/data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv
export CASF_OFFLOAD_REMOTE_RUN_ROOT=$CASF_OFFLOAD_REMOTE_BASE/$CASF_RUN_ID
export CASF_QWEN_WORKERS=5
sbatch --parsable --export=ALL "$CASF_REPO_ROOT/scripts/inference_eight_gpu_production.sbatch"
```

The launcher begins with five Qwen and three LoQI resident workers. A worker whose
method queue drains exits its model process, records a validated role change, and
may claim the other method. This starting split must be replaced by measured GB200
GPU-seconds before the full run.

## 8. Full production launch

Production cannot start until the user selects the 2.409 million parent-compound
or 3,565,748 enumerated-state population and its workload hash appears in the
release manifest.

```bash
export CASF_RUN_ID=chembl34-production-v1
export CASF_WORKLOAD=$CASF_NODE_ROOT/release/workloads/production.csv
export CASF_QUEUE_ROOT=$CASF_NODE_ROOT/queue/$CASF_RUN_ID
export CASF_LOCAL_SPOOL=$CASF_NODE_ROOT/spool/$CASF_RUN_ID
export CASF_OFFLOAD_REMOTE_RUN_ROOT=$CASF_OFFLOAD_REMOTE_BASE/$CASF_RUN_ID
export CASF_SHARD_SIZING_CONFIG=$CASF_REPO_ROOT/deployment/configs/shard_sizing_1gb_v1.yaml
sbatch --parsable --export=ALL "$CASF_REPO_ROOT/scripts/inference_eight_gpu_production.sbatch"
```

The versioned sizing policy uses measured upper-rounded storage rates of 300 bytes
per Qwen attempt and 1,700 bytes per LoQI attempt. It claims approximately
3,333,334 Qwen or 588,236 LoQI attempts per 1 GB shard and records the policy hash
(`14a7abc223767444c8f539f883a6578418af4b379cfda14a5e66ea97e71adf87`)
and resolved limits in every shard. Generation remains bounded to one molecule's
result buffer, and the worker refreshes every claimed item's lease after each
molecule. Manual item/attempt limits remain available only as an explicit paired
override for smoke and recovery tests.

## Monitoring, recovery, and safe shutdown

```bash
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" queue-status --queue "$CASF_QUEUE_ROOT"
"$CASF_ENV_ROOT/qwen-hf/bin/casf-inference" spool-status \
  --config "$CASF_REPO_ROOT/deployment/configs/offload_100gb_v1.yaml" \
  --spool "$CASF_LOCAL_SPOOL"
find "$CASF_LOCAL_SPOOL/.offload/batches" -name receipt.json -print
```

For a safe operator-requested shutdown, signal the batch shell instead of cancelling
the allocation. The launcher stops the worker step, releases each stopped worker's
running queue items, stops continuous transfer, and drains verified completed shards
while node-local storage is still mounted. It also receives the same signal ten
minutes before the Slurm time limit.

```bash
scancel --signal=USR1 "$CASF_JOB_ID"
squeue -j "$CASF_JOB_ID"
```

Wait for the job to leave the queue only after its log reports `status: drained`.
Do not follow the signal with an ordinary `scancel` unless the controlled shutdown
has failed and loss of the current partial shard is accepted. Re-submit with the
same queue, spool, workload, and run ID. Never delete `.partial` or queue state
manually. A repeated offload resumes the frozen batch and local files are removed
only after the returned receipt validates.

