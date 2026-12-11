# Firebird B200 1k × 1k execution ledger

## 2026-11-25T23:07:26+04:00 — assignment accepted

- Authoritative handoff read in full: `FIREBIRD_EXECUTION_AGENT_BRIEF.md`.
- Source base verified clean at `b4c00529bff64006818edb4573a9bed72251c8c2`.
- Focused branch created: `codex/firebird-b200-1k`.
- Firebird controller reached as `vm-controller`.
- All eight-B200 nodes were `DOWN`, `DRAIN`, or `NOT_RESPONDING`; no jobs were
  queued for the account. No dead-queue job was submitted.
- The seven-artifact bundle independently passed checksum verification with
  content identity `db56e885b8367a1cfb4e6d2000292171e23756eedfd81212bb6c341d1cb2a72e`
  and total size 6,246,416,777 bytes.
- The authoritative index contains 1,780,588 unique ligand IDs. The clean stereo
  cohort contains 1,319,069 rows (`none`: 833,811; `fully_specified`: 485,258).
- `/mnt/weka` had approximately 8.7 TiB free. The Firebird release destination did
  not yet exist.
- The inherited Python 3.10 test environment failed during collection because it
  lacks `tomllib`; a repository-local Python 3.13 development environment was
  created before collecting baseline test evidence.

Independent YSU preparation continues while Firebird nodes are unavailable.

## 2026-11-25T23:58:00+04:00 — YSU preparation validated

- Froze the deterministic primary 1,000 and nested optimization 100 workloads at
  `/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/workloads/firebird_b200_v1`.
- Primary selection SHA-256: `9e34ad8d700bdbc978cccc9299011a6299f150e2be486ccc21b92e3aa6d59d24`.
- Optimization selection SHA-256: `d61e0ad9c9a4754faed4e815401a2793e643671714c2942b68049b596f93c741`.
- Implemented exact gap-free method-local queues, a single IPC queue writer,
  run-scoped attempt seeds, bounded resumable shards, serial Qwen/LoQI phases,
  graceful `USR1` shutdown, Parquet/Zarr production storage, deterministic token
  retention, YSU-side verified shard pulls, run manifests, and the final exact
  coverage audit.
- Added the required four-candidate Qwen and four-candidate FP32 LoQI tuning
  configurations plus an all-eight-GPU, restart-safe tuning stage launcher.
- Locked the Qwen-vLLM and LoQI production environments with uv 0.11.3.
- Full repository validation passed: 293 tests passed, 1 skipped.
- Firebird still reported every eight-B200 node down or drained. The user directed
  submission anyway so the administrator can restore GPUs behind pending jobs.
  Release sealing, transfer, and Slurm submission therefore proceed without a
  live-node gate; execution remains subject to compute-node preflight.

## 2026-11-26T00:26:00+04:00 — release deployed and jobs submitted

- Sealed and independently verified release `firebird_b200_v1` at source commit
  `ada29327c03ee9fa00505aaef962b366c467fb5c`.
- Firebird independently passed every entry in `checksums.sha256`; `RELEASE_READY`
  records the exact commit.
- Firebird's shared filesystem maps rsync receiver files through a service UID and
  left transferred files mode `0600`. Two incomplete attempts were preserved as
  `firebird_b200_v1.partial-permissions-20261125T2000Z` and
  `firebird_b200_v1.partial-rsync-modes-20261126T0005` for administrator cleanup.
  Deployment was repaired by streaming a tar with explicit group-readable modes.
- Pre-execution environment review found that the separate checksummed minimal
  3DMolGen wheel was not a uv-lock dependency. Staging now installs that exact
  artifact explicitly and verifies its installed version. Superseded Qwen job
  `8904` was canceled before execution.
- Active Slurm chain:
  - `8903`: offline environment staging and compute-node validation;
  - `8905`: all-eight-B200 Qwen 20-ligand × 128-attempt screen, `afterok:8903`.
- Both jobs remain pending because all eight-B200 nodes are down or drained. No
  duplicate jobs were submitted.

## 2026-11-26T00:51:44+04:00 — offline cache repaired and release resealed

- An exact pre-execution offline rehearsal found that the first release builder
  had followed uv-cache directory symlinks and produced empty directories where
  uv expected links into `archive-v0`. The `ada29327` release marker was revoked
  before any job ran, and superseded Qwen job `8905` was canceled before
  execution.
- The release builder now preserves and rewrites uv-cache symlinks, packages the
  cache as `uv-cache.tar.zst`, and stages that archive before the two frozen
  offline `uv sync` operations. The corrected cache contains 320 symlinks.
- Rehearsed the corrected cache entirely offline into fresh Qwen-vLLM and LoQI
  environments. Qwen imported PyArrow 26.0.1, Torch 2.14.0, Transformers 5.22.0,
  vLLM 0.34.0, and Zarr 3.4.2; LoQI imported PyArrow 26.0.1, Torch 2.12.0,
  PyG 2.8.0, torch-scatter 2.1.2+pt212cu132, torch-sparse
  0.6.18+pt212cu132, and Zarr 3.4.2. The pinned inference wheel installed and
  reported version `0.1.0+8c5bb570`.
- Rebuilt release `firebird_b200_v1` at source commit
  `7fc04b0a5bb16f99a51f1569fbe2748871bd9067`. All 43 checksums passed locally
  and independently on Firebird. Firebird's new `RELEASE_READY` records that
  commit and verification time `2026-11-25T20:51:16Z`.
- Preserved the revoked release as
  `firebird_b200_v1.superseded-malformed-cache-ada29327-20261126`. Together with
  the two earlier mode-damaged partials, it should be removed by the Firebird
  administrator after review. The active release is readable and writable by
  `cloud-users`; `/mnt/fs2` has 39 GiB free and the separate staging filesystem
  has 57 GiB free.
- Active Slurm chain:
  - `8903`: sealed-release staging and compute-node validation;
  - `8906`: all-eight-B200 Qwen 20-ligand × 128-attempt screen,
    `afterok:8903`.
- Both jobs remain pending and protected by the dependency chain while every
  eight-B200 node is down or drained.

## 2026-11-26T01:10:46+04:00 — authoritative preflight contract completed

- A second line-by-line audit against the authoritative handoff found that the
  `7fc04b0a` release carried only the Qwen-vLLM and LoQI lock files and stopped
  staging after import checks. It therefore did not yet carry the required
  Qwen-HF correctness environment or require valid GPU samples from both methods.
  Its release marker was revoked and dependent Qwen job `8906` was canceled while
  pending; neither job had executed.
- Source commit `62329029220c31a67656a0368599a7b320d88ea2` adds the frozen Qwen-HF
  lock, a relocatable CPython 3.10.20 archive, exact offline installation of all
  three environments, hardware capture, CUDA/PyG and tokenizer/model preflight,
  and mandatory one-attempt Qwen+FSQ and FP32 LoQI smoke generation. Staging now
  writes checksummed preflight evidence and cannot release its dependency unless
  both methods produce valid coordinates.
- Full validation passed at the new source commit: 295 tests passed, 1 skipped.
  A fresh release-only rehearsal extracted the source, 320-link uv cache, and
  portable interpreter, installed all three environments with network access
  disabled, installed the pinned inference wheel in both Qwen environments, and
  verified all artifact hashes and imports. The environment versions were Qwen-HF
  Torch 2.13.0/Transformers 5.14.1, Qwen-vLLM Torch 2.14.0/Transformers 5.22.0/
  vLLM 0.34.0, and LoQI Torch 2.12.0/PyG 2.8.0.
- Updated only the changed checksummed files on Firebird through a separately
  verified patch tree so `/mnt/fs2` never fell below the 30 GiB stop threshold.
  Firebird then passed all 46 release checksums and resealed source commit
  `62329029220c31a67656a0368599a7b320d88ea2` at
  `2026-11-25T21:09:56Z`. It has 41,200,123,904 free bytes.
- Active Slurm chain:
  - `8903`: three-environment staging, GPU preflight, and valid-method smokes;
  - `8907`: all-eight-B200 Qwen four-candidate 20-ligand × 128-attempt screen,
    `afterok:8903`.
- Both jobs remain pending because every eight-B200 node is down or drained.

## 2026-11-26T01:49:30+04:00 — Firebird disk headroom restored

- `/mnt/fs2` was below the 50 GiB aggressive-offload threshold because the
  explicitly revoked malformed `ada29327` release still occupied 27 GiB beside
  the verified active release.
- Preserved its release manifest, checksum list, checksum-verification log, and
  revoked marker on YSU under
  `/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/control/`
  `superseded-malformed-cache-ada29327/`, including a new checksum file for those
  records.
- Removed only
  `firebird_b200_v1.superseded-malformed-cache-ada29327-20261126` after confirming
  that no process referenced it. The verified active release, pending jobs,
  workloads, and results were untouched. Free Firebird shared storage increased
  from 41,200,123,904 to 68,883,054,592 bytes.
- The two service-UID/mode-damaged partial transfers remain preserved for
  administrator cleanup; they are not part of the active release.
