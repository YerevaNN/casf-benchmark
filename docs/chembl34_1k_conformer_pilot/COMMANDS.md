# Commands

> The commands below document the original fixed-count pilot and are retained for
> historical recovery only. They are not the tiered production path. Use the
> installed `casf-inference` command and the exact procedures in
> `H100_PILOT_RUNBOOK.md` and `GB200_BOOTSTRAP_RUNBOOK.md`. In particular, do not
> launch the old full-pilot example with `N_ATTEMPTS=1000` for both methods; the
> frozen ceiling contract is 750 Qwen plus 250 LoQI from
> `workload_primary_ceiling_v1.csv`.

Run these from `/mnt/weka/mbedrosian/code/casf-benchmark-chembl34-pilot`
with the repository virtualenv active for CPU steps:

```bash
source .venv/bin/activate
```

External artifacts go to `/mnt/weka/mbedrosian/data/chembl34_conformer_pilot`.
That directory is not part of git. Shard checksums live in each
`shard.json` (`attempts_sha256`, `coords_uncompressed_sha256`,
`coords_stored_sha256`).

## Manifest

```bash
python scripts/pilot_build_manifest.py \
  --output-dir data/pilot/chembl34_v1
python scripts/pilot_build_manifest.py \
  --output-dir data/pilot/chembl34_v1 \
  --validate-only
```

## Smoke (10 molecules, 20 attempts, both methods)

```bash
mkdir -p /mnt/weka/mbedrosian/data/chembl34_conformer_pilot/logs
METHOD=qwen_1p7b_fsq \
MANIFEST=$PWD/data/pilot/chembl34_v1/manifest_smoke.csv \
CONFIG=$PWD/src/casf_benchmark/config/pilot_smoke.yaml \
RUN_ID=smoke-v1 N_ATTEMPTS=20 MOLECULES_PER_SHARD=10 \
sbatch --job-name=pilot-smoke-qwen --time=02:00:00 --array=0-0 scripts/pilot_generate.sbatch

METHOD=loqi \
MANIFEST=$PWD/data/pilot/chembl34_v1/manifest_smoke.csv \
CONFIG=$PWD/src/casf_benchmark/config/pilot_smoke.yaml \
RUN_ID=smoke-v1 N_ATTEMPTS=20 MOLECULES_PER_SHARD=10 \
sbatch --job-name=pilot-smoke-loqi --time=02:00:00 --array=0-0 scripts/pilot_generate.sbatch
```

## Tuning

Qwen batch sizes 256, 384, 512, and 768, on the first 64 primary molecules,
64 attempts each. Each batch size is a separate run id. LoQI reference
batch sizes are 512, 768, and 1024 under the same pattern.

```bash
for BATCH in 256 384 512 768; do
  METHOD=qwen_1p7b_fsq \
  MANIFEST=$PWD/data/pilot/chembl34_v1/manifest_primary.csv \
  RUN_ID=tune-qwen-bs${BATCH} N_ATTEMPTS=64 MOLECULES_PER_SHARD=64 \
  BATCH_SIZE=${BATCH} \
  sbatch --export=ALL,BATCH_SIZE=${BATCH} --array=0-0 scripts/pilot_generate.sbatch
done

for BATCH in 512 768 1024; do
  METHOD=loqi \
  MANIFEST=$PWD/data/pilot/chembl34_v1/manifest_primary.csv \
  RUN_ID=tune-loqi-ref${BATCH} N_ATTEMPTS=64 MOLECULES_PER_SHARD=64 \
  REFERENCE_BATCH_SIZE=${BATCH} \
  sbatch --export=ALL,REFERENCE_BATCH_SIZE=${BATCH} --array=0-0 scripts/pilot_generate.sbatch
done
```

`BATCH_SIZE` and `REFERENCE_BATCH_SIZE` override the frozen YAML for that
job. Each value uses its own run id because the batched sample depends on
the batch size. The first array task is the first 64 primary molecules,
which is a uniform-hash prefix rather than the stress set.

## Full pilot

Twenty shards of 50 molecules. Re-submit the same array to resume. Completed
shards are skipped.

```bash
METHOD=qwen_1p7b_fsq \
MANIFEST=$PWD/data/pilot/chembl34_v1/manifest_primary.csv \
RUN_ID=pilot-v1 N_ATTEMPTS=1000 MOLECULES_PER_SHARD=50 \
sbatch --array=0-19 scripts/pilot_generate.sbatch

METHOD=loqi \
MANIFEST=$PWD/data/pilot/chembl34_v1/manifest_primary.csv \
RUN_ID=pilot-v1 N_ATTEMPTS=1000 MOLECULES_PER_SHARD=50 \
sbatch --array=0-19 scripts/pilot_generate.sbatch
```

## QC, diversity, projection

```bash
python scripts/pilot_qc.py \
  --manifest data/pilot/chembl34_v1/manifest_primary.csv \
  --method-root /mnt/weka/mbedrosian/data/chembl34_conformer_pilot/pilot-v1/qwen_1p7b_fsq \
  --output data/pilot/chembl34_v1/qc_qwen.json

python scripts/pilot_analyze.py \
  --manifest data/pilot/chembl34_v1/manifest_primary.csv \
  --population-summary data/pilot/chembl34_v1/population_summary.json \
  --data-root /mnt/weka/mbedrosian/data/chembl34_conformer_pilot \
  --run-id pilot-v1 \
  --output data/pilot/chembl34_v1/pilot_summary.json
```

QC writes `qc_flags.npy` beside each shard and does not rewrite `coords.f32.zlib`.
