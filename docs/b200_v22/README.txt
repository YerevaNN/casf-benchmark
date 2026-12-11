V22: four-B200 Qwen / CoordToken handoff
Documented 2026-11-30. This handoff does not submit a job.

Start here
----------
V22 is the measured full_s2048_import_cache experiment from Firebird job 10498.
It generated 1,000,000 attempts in 486.391 seconds including metadata-cache
preparation, on four B200s: 13.585 times faster than the basic HF baseline.
It remains the best measured full-million version in this campaign.

The implementation is together under scripts/b200_throughput/ on branch
codex/b200-paper-throughput. The checkout containing this handoff is:
  /mnt/weka/mbedrosian/code/casf-benchmark-b200-throughput
These files are on the throughput branch, which has not been merged into the
main checkout. The exact V22 source commit is:
  b83a5137c8769c7d250f616da323a4f8fc3282f2
Current branch HEAD also contains later experiments. Use the pinned commit or
the frozen code bundle below to reproduce V22, rather than assuming HEAD is V22.

This directory contains:
  README.txt            Human handoff, behavior, settings, results and cautions.
  resolved-config.json  Byte-for-byte copy of the ACTUAL full-generation config.
  provenance.json       Source/config hashes, original paths and measured results.

Path abbreviations used below (ordinary paths, not required environment vars):
  B = /mnt/weka/mbedrosian/outputs/b200-throughput-pilot-20261127
  R = B/verified-backups/qwen-throughput-optimization-v22
  F = /mnt/fs2/casf-chembl34/experiments
R is on Weka; F is on Firebird. Another machine needs access or an explicit copy.

What the pipeline does
----------------------
- Read the frozen 1,000-ligand ChEMBL manifest. Give each GPU every fourth row
  (rank::4), so each handles 250 ligands and 250,000 attempts independently.
  Each GPU has its own complete Qwen and CoordToken replica; no tensor parallelism.
- Use vLLM to generate token sequences, with 1,000 attempts for each ligand.
  Admit two ligands together, normally 2,000 requests, with a 2,048-sequence cap.
- Strictly parse each continuation and require the original ordered molecular
  graph, stereochemistry labels, charges and hydrogen information to match.
  Preserve rejected attempts and their reasons; do not silently repair molecules.
- Decode accepted coordinate codes in FP32 batches of 256 using captured CUDA
  graphs. TF32 remains enabled. Overlap decoding/storage with the next generation
  group, using one decoder owner and a bounded pending queue per GPU.
- Save raw token IDs and lossless, uncompressed NPZ results: tokens, coordinates,
  statuses, attempt indices and seeds. Seal each ligand with a checksum receipt.
- Separately replay the SAME saved codes through the scalar FP32 decoder and
  compare every attempt. This audit generates no additional Qwen samples.

Compared with basic HF, the main changes are vLLM's continuous batching instead
of ordinary HF generate batches of 128, batched/captured coordinate decoding,
generation/decoding overlap, and less repeated CPU setup. This is the same model,
decoder and sampling distribution; HF and vLLM need not sample identical tokens.

Effective settings and why they were retained
--------------------------------------------
The exact values are in resolved-config.json; the important ones are:

  Hardware                  4 B200s, 4 workers, 16 CPU cores per worker
  Qwen / CoordToken dtype   BF16 / FP32; TF32 on, float32 matmul precision high
  active_sequences          2048
  experiment.ligand_group_size  2
  decoder_chunk / graph     256 / true
  max_model_len             2048
  max_num_batched_tokens    4096
  gpu_memory_utilization    0.60
  enable_prefix_caching     false
  async_scheduling          true
  vllm_multiprocessing      true, fork; defer parent CUDA initialization
  scheduler_cls             final_only_scheduler.FinalOnlyAsyncScheduler
  metadata_cache_workers    8
  compress_outputs          false
  minimum_free_vram_fraction 0.05, device-wide NVML monitoring
  storage_floor_bytes       34359738368 (32 GiB)

- Prefix caching is off because its bookkeeping cost exceeded its reuse benefit
  in this workload. The later full-million prefix-on experiment took 529.681s
  including metadata preparation, versus V22's 486.391s. This is workload-specific.
- Reserving 60% for vLLM leaves room for the coordinate decoder, its captured
  graphs and CUDA buffers on the SAME GPU. This is a vLLM allocation target,
  not the total VRAM utilization or a limit on GPU execution. Preflight means
  warming/checking all decoder plans for the actual 250-ligand shard and stream
  before admitting requests. Minimum observed device free VRAM was 13.9309%.
- The eight metadata workers scan installed Python-package metadata on CPUs and
  build the same ordered dependency mapping once. They do not generate molecules.
  Immutable import/file-stat caches and native vLLM environment caches avoid
  repeated filesystem/env lookups. Rebuild caches if the environment changes.
- Final-only delivery suppresses intermediate frontend messages while retaining
  native scheduler/request state, stopping and final results. The allocation
  shortcut skips verified no-op allocation work; unsupported cases use native
  behavior. SamplingParams objects are request-owned and avoid redundant clones.
- The sampler skips random-noise work only for completely masked (-inf) tiles;
  native top-k, seeds, noise and reduction behavior remain. These hooks check
  pinned native source hashes; dependency upgrades require revalidation.

Sampling is temperature=1, top_p=1, top_k=50, max_new_tokens=1000, stop ID 151672,
suppressed IDs 151929..151935, ignore_eos=true, seed_base=20261127. Per-attempt
seeds use core.attempt_seed(seed_base, topology_id, attempt_index).
Qwen CUDA graph capture sizes are [1,2,4,8,16,32,64,128,256,512,1000,1024,2000,2048].

Model and input identity
------------------------
Correct CoordToken Qwen model (step 41054), atom12_reg1 decoder; do not substitute
the old, incorrect FSQ step-28320 checkpoint, which was removed.
  model:   F/qwen-paper-throughput-v1/model
  decoder: F/qwen-paper-throughput-v1/decoder.pt
  model weight SHA256:
    d21a09fe5931140e1f21f6c7aea0a29e89b8f2e8456d6ed186726e3f75d2ca4d
  decoder SHA256:
    37e5aa88c6e3de1dc04e87797b24ee1289eabc05b629719e3963301711390b32
  input: B/deployment/inputs/primary_1k.csv
         (Firebird: F/qwen-paper-throughput-v1/inputs/primary_1k.csv)
  input SHA256:
    71539306ee3b158abaa0441854a7de6c91b7156590c6c17bdd15aa94ed2a1c78
Use generator_prompt_smiles unchanged. The set contains 989 neutral and 11
charged molecules; explicit hydrogens in supplied prompts are retained.

Fresh decoder verification (2026-11-30)
--------------------------------------
See decoder-verification.json for the exact evidence paths and hashes. The
original training dataset, its tokenizer manifest, the original decoder release,
the deployed checkpoint and the loaded codec all identify the same CASF-filtered
atom12_reg1 decoder: SHA256 37e5aa88...1390b32. Its FSQ has twelve two-level
dimensions (4,096 codes) and one molecular register transmitted before atom codes.

- Native decode_mol replay: 896 saved attempts across the frozen 112-ligand panel,
  including all 11 charged molecules. All 881 accepted outputs decoded to finite
  coordinates; all 15 rejected graph mismatches retained their original status.
  Maximum coordinate-component difference from saved V22 was 0.006755054 A,
  below both the preferred 0.01 A and authorized 0.05 A bounds in this sample.
- Original-batch-layout replay: all 1,000 saved attempts for each of 26 ligands,
  including every ligand with a compacted-batch difference plus three long-ligand
  controls. All 25,867 accepted coordinate arrays were BITWISE IDENTICAL to V22;
  all 133 rejected slots retained their original statuses. Maximum drift: 0 A.
- The first compacted-batch replay exceeded its stricter 0.0001 A comparison
  criterion (92 arrays differed; maximum 0.000790596 A). Its failed raw receipt
  is retained. Replaying the original batch layout reproduced every coordinate
  exactly, without changing any threshold or checkpoint.
- The codec's older mixed-data default hash (29d487cf...) and the original HF
  export's stale declaration are not the corpus decoder. V22 explicitly passes
  both checkpoint path and expected SHA256. The negative check rejected that
  older hash against the deployed file. Keep these explicit arguments.

This verification generated zero new Qwen samples. Jobs 10536 and 10537 replayed
saved tokens on one B200. Complete records and native decoded examples are in:
  B/decoder-recheck-v22-20261130/ (REPORT.json, decoded_examples.sdf, decoded/*.npz)
  B/decoder-recheck-layout-v22-20261130/ (REPORT.json, decoded/*.npz)
This confirms decoder identity/reproduction; the full physical-quality findings
and their limits below still apply.

Independent tokenizer check (2026-11-30)
---------------------------------------
See tokenizer-verification.json. Matching saved coordinates alone could miss a
wrong tokenizer/decoder shared by the generation and replay paths. This check
used the original training artifacts as the independent reference:

- The training run's resolved configuration names the final-compat-v1 tokenizer
  bundle and its content digest. All seven actual tokenizer assets (tokenizer
  JSON/config, vocabulary, merges, added/special tokens and chat template) match
  that bundle byte for byte in the original HF export, local deployment and
  current Firebird deployment. The original job 10498 preflight receipt records
  those same hashes, establishing which artifacts were verified for that run.
- Every one of the 151,929 token-to-ID entries matches. All 4,096 geometry IDs
  match. The 151,673-token source alphabet is preserved; the training wrapper
  appends exactly the expected 256 compatibility tokens. Keep the training
  wrapper rather than substituting the smaller release tokenizer directory.
- Re-decoded every saved token stream with the original training tokenizer and
  the deployed tokenizer: 1,000 ligands, 1,000,000 attempts, ZERO text differences.
  Every saved NPZ checksum and attempt index was checked. None of the 992,301
  accepted outputs contains a legacy binned-coordinate token or lacks markers.
- Deliberately swapping two geometry IDs was detected. The older incorrect
  release actually shares all 4,096 geometry IDs, so geometry-ID checks alone
  cannot identify the learned coordinate decoder. The separate training-dataset,
  tokenizer, original job receipt and loaded-checkpoint hashes all bind V22 to
  the CASF-filtered 37e5aa88... decoder; the fresh coordinate replay checks that
  pairing's output. Both links must be checked.

The full text check took 59.684s on six CPU workers, with no GPU job or new Qwen
generation. Complete proof, original job receipt and audit source are in:
  B/tokenizer-recheck-v22-20261130/
These checks strongly support the correct tokenizer/decoder pairing for recorded
V22 artifacts; they do not justify an absolute guarantee against every possible
software/data error or guarantee physically correct molecules.

Dashboard model identity (2026-11-30)
------------------------------------
The dashboard family qwen_1p7b_v2_coordtoken_step41054, displayed as "v2 1.7B
CoordToken", uses the same underlying model weight file as V22. Its seven
tokenizer assets, model config and decoder contract also match V22 exactly.
Generation metadata for core (94 ligands), four ref shards (1,044 ligands) and
PLINDER (22 molecules) names the same step-41054 model and CASF-filtered decoder.
The main database matches the current published release's SHA256. Its 3,414
per-ligand rows for this family match the source analysis CSVs across 236,848
numeric comparisons, with zero mismatches at 1e-10 relative/absolute tolerance.
Catalog metadata tables
omit this family, so check actual result tables when identifying displayed runs.
Other Qwen dashboard families use other checkpoints. Published PLINDER sidecar
contents were not independently queried in this check. Proof and source paths:
  B/dashboard-identity-check-20261130/REPORT.txt and REPORT.json

Where to read the code
----------------------
All paths below are relative to scripts/b200_throughput/ at the pinned commit:
  optimization_full.py          Full-generation worker and separate scalar audit
  models.py                     HF/vLLM loading, sampling, precision, memory checks
  core.py                       Strict parser/graph match, seeds, budgets, storage
  optimized_decoder.py          Reused FP32 buffers, batch256 CUDA graphs, preflight
  final_only_scheduler.py       Final-only frontend delivery with native updates
  decode_allocation.py          Guarded allocation shortcut
  masked_gumbel.py              Skip completely masked sampler tiles
  package_distribution_cache.py Package metadata cache and parallel preparation
  immutable_import_cache.py     Immutable environment import/file-stat caching
  optimization_metrics.py       Paired scalar error, RMSD, signed-volume checks
  optimization_engine_gate.py   Native/repeated-output qualification gates
  optimization_engine_campaign.py / optimization_full_campaign.py
                                Historical controller, validation and aggregation
  azure_tables.py               Durable publication outbox and separate uploader

R/code-engine/ contains the complete frozen submitted code, including four staged
files absent from the pinned Git tree: optimization_engine_launch.sbatch,
optimization_full_slot.sh, shared_storage_env.sh and toolchain_env.sh. Preserve
all four when staging a reproduction. Every tracked source file in this bundle
was checked against the pinned commit; all 50 frozen payload hashes also matched
when this handoff was written. The frozen bundle is the complete launch reference.

Runtime and measured result
---------------------------
Same four GPUs, 1,000 ligands x 1,000 attempts per measured full run:

  Basic HF                                   6607.736s (110m 08s)
  Earlier vLLM + scalar decoder               1695.282s (28m 15s)
  V19 incl. metadata preparation               497.557s ( 8m 18s)
  V22 full-generation cold wall                471.814s ( 7m 52s)
  V22 metadata preparation                     14.577s
  V22 total including that preparation         486.391s ( 8m 06s)
  V22 separate scalar audit                    222.171s ( 3m 42s)

486.391s includes imports, initialization, graph warmup, generation, parsing,
decoding, storage and final checksum/coverage verification, plus metadata prep.
It excludes Slurm queue time, qualification gates, the scalar audit and later
physical-quality analysis. Quoting 14.005x HF uses 471.814s; the conservative
comparison including cache preparation is 13.585x. Adding the scalar audit gives
708.562s for measured generation + metadata preparation + scalar validation.
The original job also ran two 112,000-attempt gates: 1,224,000 new attempts total,
of which exactly 1,000,000 belong to the timing above. No 100M run was measured.

V22 accepted 992,301/1M: 7,281 graph mismatches and 418 parse failures. HF accepted
992,306/1M. V22 matched V19's tokens/statuses and all 992,301 accepted coordinate
arrays exactly. Versus scalar decoding of V22's SAME codes: maximum component
drift 0.013947845 A; two outputs exceeded 0.01 A, none exceeded the authorized
0.05 A bound; zero status mismatches or robust handedness flips; p99 aligned RMSD
0.000368274 A. Thus the preferred 0.01 A bound was NOT met for every output.

Full saved-output physical-quality review (HF and V22, all 1M attempts each):
- Geometry + requested 3D stereo passed: HF 90.7167%, V22 90.7508% of attempts.
  Paired ligand-bootstrap difference: +0.0341 percentage points, 95% interval
  [-0.032205, +0.1025]. No meaningful aggregate regression was observed here.
- Tetrahedral mismatch among stereo-bearing accepted outputs: 14.2523% HF,
  14.2606% V22. Exact graph stereo labels do NOT prove correct 3D handedness.
- Mean ligand pair RMSD: 1.819595 A HF, 1.817579 A V22 (500 sampled pairs/ligand).
- Median ligand-level shift in median raw MMFF94s energy: +0.007397 kcal/mol,
  with 999 supported ligands, fresh unminimized native forcefields.
99.23% acceptance is parser/graph success plus finite coordinates, not physical
validity. These checks support similar HF/V22 quality on this set; they are not
full PoseBusters validity, reference-conformer coverage or a docking evaluation.
Both arms have real geometry/stereo failures. Coordinate filtering remains useful.

Evidence and saved output locations
-----------------------------------
  R/OPTIMIZATION_REPORT.json                     Full timing, loss and eligibility
  R/ENGINE_GATE_REPORT.json                      Two qualification gates
  R/resolved/full_s2048_import_cache.json         Original resolved generation config
  R/source-manifest-engine.json                  Submitted payload SHA256 manifest
  R/SUBMITTED_ENGINE.json                        Job and original source identity
  R/results/provenance/TRANSFER_VERIFIED.json     Verified Weka transfer receipt
  R/workers/rank-N/results/full_s2048_import_cache/TOPOLOGY_ID.npz
                                                 Saved outputs, N=0..3
  B/optimization-results/FULL_MILLION_RESULTS.csv All full-million versions
  B/full-quality-v22/FULL_QUALITY_REPORT.txt      Full HF/V22 physical-quality review
  B/full-quality-v22/COMPARISON.json              Quality metrics and uncertainty
  B/full-quality-v22/PROVENANCE.json              Quality source/checksum evidence
Many scientific NPZ files were offloaded from Firebird after verified Weka backup.
Use R for saved outputs; do not assume the old Firebird results are still present.
Azure outboxes exist, but the run report says awaiting_connection; publication
has not been confirmed. Outbox creation is not evidence of an Azure upload.

Reproduction and handoff cautions
---------------------------------
1. Begin with the pinned source/frozen bundle and resolved-config.json. It is an
   exact historical snapshot, not a portable launcher. Its original paths and
   budgets identify completed results; use a new output root for any future run.
2. Do not run raw config-engine.json as if it were the effective worker config.
   The controller inherited V19 settings, selected graph256 and merged overrides.
   Raw top-level settings include older values. The supplied resolved snapshot
   removes that ambiguity and matches the full-run report's recorded SHA256.
3. Historical coordinate_atol=0.0001 and batched_coordinate_atol=0.001 remain in
   the snapshot for earlier stages. V22's full scalar eligibility uses
   permissive_coordinate_atol=0.05, with preferred_coordinate_atol=0.01. Preserve
   exact graph/stereo/charge/H matching. The older throughput README describes
   earlier pilot stages; it is not the V22 configuration specification.
4. Use the existing Firebird runtime:
     /mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python
   Observed vLLM=0.34.0 and torch=2.14.0+cu130. The launcher also uses the staged
   qwen-paper-throughput-v1/runtime directory and locked GCC/CUDA toolchains.
   Keep native source-hash checks. Changing libraries/hardware needs validation.
5. The worker entry point is optimization_full.py --config PATH --phase generate
   (or --phase audit). It expects a real four-task Slurm allocation, one visible
   GPU per task, prepared directories and a verified deployment receipt for the
   CURRENT job. The historical controller creates these, builds metadata, runs
   gates, generates, audits and aggregates. Do not invoke the worker alone or
   fabricate the receipt to bypass checks. Reusing the original controller also
   needs its qualified previous-run reports/configs; it is not a standalone CLI.
6. Keep caches, models, logs, temporary files and results under shared /mnt/fs2
   project storage on Firebird; preserve account HOME. Retain the shared-storage
   and toolchain helpers. Reserve output headroom ABOVE the 32 GiB stop floor,
   accounting for every concurrent job; 32 GiB free is not a start budget.
7. This handoff does not promote later batch_request_updates.py/batched_scheduler.py
   or resident/3072-sequence/profile variants into V22. A later 100k paired test
   saved about 3.3% walltime with exact outputs; it has no measured 1M result.
   Similarly, goal_reached=false / further_optimization_needed in the old report
   refer to the stricter 423.821s target, not a failed validation or a live job.

Suggested instruction to another agent:
  Read docs/b200_v22/README.txt, resolved-config.json and provenance.json in the
  throughput worktree first. Treat job 10498 / commit b83a5137c8769c7d250f616da323a4f8fc3282f2
  as the V22 reference. Use the frozen bundle for original launch dependencies,
  and the verified Weka backup for saved outputs. Keep later experiments separate.
