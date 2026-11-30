Paper-pair four-B200 throughput pilot

For the qualified V22 implementation, resolved settings, results and agent
handoff, start with ../../docs/b200_v22/README.txt. The sections below describe
the earlier pilot and its original thresholds; they are not the V22 specification.

Use all four GPUs on Firebird b200-4c. Each GPU has one independent Qwen +
CoordToken replica. Both full implementations use the same four GPUs and 16 CPU
cores per GPU. Global manifest positions rank::4 assign 250 of the frozen 1,000
ligands to each full-run worker, and 25 of the frozen 100 to each screen worker.
Each selected ligand still receives exactly 1,000 attempts, not 4,000.

First validate the frozen 100-ligand panel plus 12 charge/length stress cases,
with four HF attempts per case. Recover with those saved HF IDs, then check one
vLLM request repeated on all 112 cases and two requests repeated on 16 cases.
validate_campaign.py runs this as two four-worker phases. The recovery adds
256 attempts to the 656 already charged, within the unchanged 1,024 reserve.
The continuation then runs global phases, all four workers finishing each:
  hf_full, baseline_replay, screen_control, screen_a2, screen_a4,
  candidate_full, report.
baseline_replay compares every saved baseline attempt across all 1,000 ligands
with the optimized parser/decoder. It samples no new Qwen continuations.

Each screen reloads its model replicas and replays/warmups from saved inputs;
those costs are included in its complete elapsed time. The parent selects ONE
mode for all four GPUs using aggregate successful outputs / complete elapsed
wall time. It never sums worker durations to calculate node throughput. An
ineligible worker makes the entire mode ineligible. Mode B remains unsupported.

Full-run total: two x 1,000,000 attempts. Screen total: three x 100,000 attempts.
All four workers SHARE the 1,024-attempt smoke/debug reserve. Per-worker budget
quotas are exactly one quarter of the global limits. Maximum: 2,301,024 attempts.
No 100M run. Each worker's pipeline limit is 1, 2 or 4 admitted ligand batches;
node-wide bounds are therefore 4, 8 or 16. There are no cross-GPU work queues.

Models, environments, temp files, caches, logs and outputs stay on shared storage.
The four replicas read the same immutable model files; staging does not make four
filesystem copies or install four environments. The parent verifies all artifact
hashes once on the compute node; workers check that job's receipt and file stamps.
The shared-storage helper gives each Slurm rank its own temporary directory.
It preserves account HOME; application caches are explicitly on shared storage.

Sampling remains temperature=1, top_p=1, top_k=50, 1,000-token limit, stop ID
151672, and suppressed IDs 151929..151935. HF uses ordinary generate with batch
size 128, BF16 SDPA and the FP32 reference decode_mol. vLLM uses explicit per-
attempt seeds, ignores the model's separate default EOS, and masks suppressed
IDs through the pinned token-ID bad-word support. HF records its batch RNG seed.
HF/vLLM sampled tokens may differ; scheduling variants must match their vLLM
control exactly, with unchanged graph/stereo/charge/hydrogen decisions and statuses.
TF32 stays enabled. Expanded validation measures a fixed 0.001-angstrom bound
for batching and the original 0.0001 bound for scalar decoding. If ANY validation
case exceeds the batching bound, decoder-selection.json chooses the validated
scalar direct-array path. Full-baseline replay can also withdraw batching before
the screens. Neither threshold increases automatically. Report the selected path
and actual numerical differences; do not claim a batched optimization if rejected.

Per-worker compressed NPZ files keep raw float32 coordinates, all completion IDs,
statuses, seeds and attempt indices. Commit receipts are checksummed. The parent
verifies disjoint coverage against frozen manifests and reconstructs global order
by those manifests; parallel filesystem completion times do not define order.
Reservations are durable before model calls. Failures remain charged. Completed
outputs are never overwritten. Explicit validation recovery reuses captured IDs;
an unfinished debug call can receive a separately charged recovery identity within
the same fixed reserve. Full-run failures never trigger replacement full runs.

STATUS.json records the global phase. Worker logs are slurm/PHASE-JOB-RANK.*;
worker data/budgets are workers/rank-N/. Only a complete campaign writes REPORT.*.
Selection requires all four workers to pass parity and memory bounds, >2% complete
wall-time improvement and higher successful throughput. Small differences retain
the simpler mode. GPU UUIDs/binding must remain distinct and stable between phases.

Validation: pytest; validate_cpu.py (all 1,000 graph contracts, 1,001 positive and
3,283 malformed/stereo parser cases, actual four-way manifest splits);
validate_pipeline.py (no GPU/model work; queue bounds/order and writer failures).
Actual GPU smoke and 100-ligand experiments run only after Slurm allocates the node.

Azure Tables: every completed main phase creates a durable azure-outbox manifest,
including lossless NPZ outputs and immutable snapshots of changing JSON reports.
azure_tables.py publishes those files as checked binary chunks plus queryable
summary fields, with read-back verification and content-based resume identities.
Publication runs separately from GPU benchmark timing. Set AZURE_TABLE_NAME and
AZURE_STORAGE_CONNECTION_STRING, or AZURE_TABLE_ENDPOINT with an existing Azure
identity. Until configured, retain all files and report awaiting_connection.
Use --publish --outbox PATH to publish an existing checkpoint without requeueing it.
Dependencies for the separate publisher: azure-data-tables and azure-identity.

vLLM reproducibility recovery: the default multiprocessing engine produced a
same-seed token mismatch. Use VLLM_ENABLE_V1_MULTIPROCESSING=0 for deterministic
offline scheduling, with VLLM_FLOAT32_MATMUL_PRECISION=high and an explicit TF32
check after engine construction. The generation owner runs the engine in-process;
CPU workers never change RNGs or precision. Mode B remains untested and skipped.
The 112 HF captures are reused. The recovered vLLM check uses one request repeated
for all 112 cases, and two requests repeated on four cases per GPU (including the
previously failing case and charge/length stress cases). These 256 new attempts
fit alongside the charged earlier attempts in the unchanged 1,024 reserve.

Experimental engine-process optimization is separately gated. With
pause_request_admission=true, sleep(level=0) pauses scheduling while the complete
request group is enqueued, then wake_up(tags=['scheduling']) resumes it. Weights
and KV memory remain resident. Test async_scheduling=false and true separately;
neither option is a validated replacement for the frozen in-process campaigns.
optimization_engine_gate.py repeats the frozen 112-ligand panel at 1,000 attempts
per ligand, charges both passes, retains every group's tokens before comparing,
and rejects any same-seed difference. Separate engine workers must also report
FP32 default dtype and high/TF32 precision. The repeat pass profiles the parent
on one warmed group; those gate timings are not throughput results.

prepare_engine_optimization.py --host-bundle --previous-root ROOT stages one
combined follow-up using the fastest eligible completed engine mode from ROOT.
It disables per-token engine statistics, writes lossless uncompressed NPZ arrays,
overlaps decode/storage, and defers parent CUDA initialization to permit fork.
Fork is rejected if parent CUDA is already initialized, if NVML/CUDA GPU identity
differs, or if the engine reports another start method. The worker extension
starts device-wide VRAM monitoring before model loading; both child and parent
minima must pass the original floor. These optional settings leave the defaults
unchanged. The same 112-ligand repeatability panel is mandatory before 1M timing.
CUDA and parent CPU profiles on the repeat pass first group are diagnostic only;
the subsequent cold full run contains no profiler. Shared storage, fixed seeds,
TF32, BF16 Qwen, FP32 decoding and exact ordered molecular checks stay required.

--masked-gumbel stages a further conditional follow-up to the host bundle.
The pinned native top-k mask, seed/position/token-index noise helper and final
reduction stay intact. Only a tile containing exclusively -inf can bypass its
noise calculation, and cached-logit paths always use the original helper.
A zero-generation GPU microbenchmark first checks native token equality for
NaNs, infinities, ties, temperatures, FP32/BF16, FP64 noise, cache writes, strided
logits, vocabulary padding and request permutation. Require at least 5% isolated
sampler gain at 2,048 requests on every GPU before spending Qwen attempts. Then
require the entire 112-ligand first pass to match the previous native sampler's
checksummed saved tokens, plus its own repeated pass. A qualifying full 1M run
still needs the complete scalar-reference loss audit. Microbenchmark speedups
must never be described as full generation speedups. All source patches are
process-local; the installed environment and earlier payloads remain unchanged.

--metadata-cache stages the host bundle with a cached dependency scan. To isolate
the cache's full-run effect, select a previous root with a qualified host bundle;
otherwise report the combined effect. Before any gate, the
controller calls the native importlib.metadata.packages_distributions once and
freezes its mapping, list order, Python environment and checksum. Workers use
this result only while importing AutoTokenizer, then restore the native API;
package version lookups and ordinary module imports remain native. Cache build
time is recorded separately as one-time preparation. Cache read/verification and
all remaining imports stay inside cold full timing. Reject another Python
environment or a changed checksum. Require exact prior native tokens on the
112-ligand panel and its own repeated panel before full 1M and scalar audit.
The strict target includes the one-time metadata cache build as well as the full
cold phase, so moving the scan into preparation cannot create a false pass.
