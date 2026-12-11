# Inference release checklist

Status: not release-ready. A checked item requires recorded evidence, not merely an
implemented code path.

## Source and reproducibility

- [x] Work began from baseline `8360655a9a76bdfb758d7956bb7bb6f758f2604f`
  on branch `codex/tiered-inference-deployment`.
- [x] Qwen-HF, Qwen-vLLM, and LoQI projects have committed `uv.lock` files made
  with required `uv 0.11.3`.
- [x] GPU-sensitive versions, PyTorch sources, PyG wheels, and the LoQI Git commit
  are immutable in the locks.
- [x] A clean local `git clone --no-local` at `dc15f6bfc` completed all three
  `uv sync --frozen --no-dev` installs, forced root-package reinstalls, dependency
  checks, isolated imports, PyG custom-extension imports, and portable artifact
  verification with `uv 0.11.3`.
- [ ] The same installation has been repeated from the user-selected reachable
  Git remote; remote selection is still pending.
- [ ] The selected Git remote (`origin` or `personal`) has been confirmed by the
  user and the immutable release commit/tag has been pushed.
- [ ] An offline wheelhouse/container has been tested, or the GB200 site has
  confirmed package internet access.

## Workloads and attempt identity

- [x] Versioned policy and materialized workloads declare per-row Qwen and LoQI
  counts, exact 3:1 splits, tiers, descriptor fields, policy version, and hash.
- [x] Primary ceiling workload contains 750 Qwen and 250 LoQI attempts for every
  target; SHA-256 is
  `91154c9195a3472ebcfacaba6cbdabe06e0a005469b0578fac419ba6fccff0f2`.
- [x] Method-local indexes and stable seeds are retained for every success and
  failure; resume validates exact budgets and counts.
- [x] Corrected explicit-H descriptors match `Chem.AddHs` for all 1,000 primary
  targets.
- [ ] User has selected parent compounds or enumerated topology states and the
  final production workload has been frozen.

## Artifacts

- [x] Manifest covers Qwen model, custom tokenizer, FSQ decoder, LoQI checkpoint,
  resolved LoQI config, node distribution, and minimal 3DMolGen wheel.
- [x] Portable artifact root has no symlinks and independently verifies all
  6,246,416,777 bytes.
- [x] Rsync staging is resumable and verifies the same artifact manifest.
- [ ] The verified bundle has been placed on the home-server path reachable from
  GB200; SSH destination is not yet supplied.
- [ ] Optional registry mode has an authorized repository and immutable revision,
  or is explicitly omitted from the release.

## Inference correctness and optimization

- [x] HF eager/static and pinned vLLM token-ID paths preserve the custom-tokenizer
  contract; vLLM cannot silently detokenize with a stock tokenizer.
- [x] Scalar and batched FSQ replay preserve attempt order, status, graph result,
  and float32 coordinates in unit replay.
- [x] Real token-stream capture and scalar/128/256/512/full replay command are
  implemented with record checksums.
- [x] LoQI uses explicit-H atom capacity, deterministic buckets, 25 steps, and no
  minimizer/AIMNet/iRMSD step.
- [x] Failed vLLM smokes returned zero valid coordinates and are recorded as
  rejected candidates rather than successes.
- [x] Corrected vLLM smoke passes with one valid decoded coordinate set.
- [ ] A longer-prompt vLLM run reports nonzero cached prompt tokens or an
  equivalent engine reuse metric; the nine-token screening prompt reported zero.
- [ ] Required Qwen and LoQI H100 matrices, stress-memory runs, and three-repetition
  finalists are complete.
- [ ] H100 winners and rejected-candidate reasons are frozen in
  `H100_OPTIMIZATION_RESULTS.md`.
- [ ] One-Qwen/one-LoQI H100 run proves concurrent residency, restart, method
  separation, queue completeness, and verified offload.

## Storage, scheduling, and transfer

- [x] Incremental `.partial` shards bound host memory, atomically finalize once,
  and validate attempt and coordinate checksums independently.
- [x] Immutable shards are attempt-sized rather than molecule-count-sized.
- [x] Mixed queues are checksummed, leased transactionally, and record controlled
  model-role changes.
- [x] Backpressure starts transfer at 40 GB, pauses at 80 GB under a nominal
  100 GB spool, retains a 20 GB free-space margin, and resumes at 30 GB.
- [x] Rsync uses `--partial --append-verify` without SSH compression; remote SHA-256
  verification and receipt validation precede local deletion.
- [x] Unit rehearsal proves interrupted transfer recovery and corrupt receipts
  never delete local data.
- [ ] Interrupted transfer recovery has been exercised with actual H100-generated
  shards.
- [ ] Real SSH offload to the home server has returned and validated receipts.

## Pilot, analysis, and release rehearsal

- [ ] Full 1,000-target 750/250 ceiling pilot is complete with exactly one row per
  scheduled attempt.
- [ ] Deterministic 192/64, 375/125, and 750/250 prefixes have validity, diversity,
  coverage, marginal-gain, and descriptor-stratified analyses.
- [ ] Both 2.409 million and 3,565,748 population projections use measured tier
  counts, valid rates, and bytes per attempt. A provisional report exists, but
  large/flexible Qwen still uses a method-global fallback and finalists lack three
  repetitions.
- [x] Full repository `pytest` passes from an activated repository virtualenv:
  278 passed and 4 skipped at frozen-stress commit `0ccd681d7`.
- [ ] Isolated clean-clone rehearsal uses only the clone, release artifact root,
  documented environment variables, and test offload destination.
- [ ] Release directory outside Git contains locks, artifact manifest/tree,
  workloads, selected configs, launchers, runbooks, release manifest, and
  `SHA256SUMS`.

The release must remain marked not ready while any required evidence above is
unchecked.

