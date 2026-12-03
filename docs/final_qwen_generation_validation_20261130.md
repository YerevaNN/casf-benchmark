# Qwen final-generation qualification — 2026-11-30

Qualification status: **four_gpu_validation_passed**. The user subsequently
delegated full production and recovery to the agent. By **2026-12-03 08:14:13 UTC**,
all 66 production jobs had finished, including the qualified job-65 partial resume.
All data is on YSU; both unrestricted full-campaign audits and final statistics have
passed. Native receipts, source cleanup and owned-loop shutdown also passed; the
campaign is complete. The chronological entries below retain earlier pending/failure
states as history. See the live continuation section in the agent handoff before
taking action; do not repeat qualification or submit completed work again.

## Results

| Gate | Slurm job | Work | Result |
|---|---:|---|---|
| Exact historical V22 reproduction | 10546 | Same 1,000 ligands × 1,000 attempts, same four physical B200s | Passed: all 1,000,000 token streams/statuses and all 992,301 accepted coordinate arrays identical |
| Tiered production-path validation | 10554 | 896 structures, 30,400 attempts | Passed: 30,281 successes, 119 recorded failures; all SDF/Zarr/Parquet/token joins audited |
| Receipt-based restart | 10559 | Resubmit all four tier jobs after source reclaim | Passed: all 16 workers resumed without generation; zero new attempts |
| Largest-molecule/fs2 validation | 10563 | 8 structures from production job 65, 8,000 attempts | Passed: 7,652 successes, 348 recorded failures; all four fs2 shards verified at YSU and reclaimed |
| Complete largest-job decoder memory check | 10565 | Actual 7,404 structures from ranks 0–3 of job 65 | Passed: 8–9 decoder widths per GPU; zero sampled attempts |
| Complete-index topology preservation | CPU | All 1,763,929 supplied structures, RDKit 2026.09.2 | Passed: zero SDF round-trip failures, zero new Qwen attempts |

Success retains V22's parser/graph/finite-coordinate definition. No physical-geometry,
energy, or conformer-uniqueness filter was applied. Failed attempts were recorded and
were not topped up. All four-GPU outputs are qualification artifacts, separate from
the final dataset.

The V22 generation Slurm step took **468.424 seconds**, versus **466.419 seconds** for
the original V22 step: approximately 0.43% slower, with exactly repeated results.
These are matching timing scopes. The original 471.814-second complete cold wall
also includes controller receipt verification, and its 486.391-second total includes
metadata-cache preparation. The initial replay report's legacy cold-wall/ratio fields
mixed those scopes; use the matched Slurm-step numbers here. Future replay reports
explicitly record the step scope and matching reference.

The intended request grouping worked on every tier:

| Budget | Ligands/group | Attempts checked | Successes | Minimum free GPU memory |
|---:|---:|---:|---:|---:|
| 10 | 200 | 8,000 | 7,899 | 24.53% |
| 100 | 20 | 8,000 | 7,992 | 28.47% |
| 800 | 2 | 6,400 | 6,394 | 36.53% |
| 1,000 | 2 | 8,000 | 7,996 | 33.90% |

The separate largest-molecule panel reached 10.02% minimum free GPU memory; the
complete job-65 decoder preflight reached 29.30%. Both exceed the 5% floor. The
largest panel's 95.65% parser/graph success rate is lower than the historical random
panel's 99.23%; it contains only eight extreme-size molecules and is not a new global
acceptance estimate. Its failures were graph mismatches (304) and parse failures (44).

A second comparison of the repeated tier runs (10549 versus 10554) found all 30,400
seeds, token streams, statuses, and saved coordinate byte strings identical. Those
repetitions are paired controls, not independent samples.

## Problems caught and fixed

- Zarr edge chunks were truncated rather than padded to the standard chunk shape;
  standard Zarr readers now work. Chunk inventory validation also handles indices
  `10.0` and above correctly.
- All-success or all-failure Parquet shards could infer incompatible null column
  types. Explicit schemas now allow combined dataset reads.
- A launcher used fresh native caches and allowed FlashInfer to write to the default
  account-home cache. Job 10547 was stopped during initialization, before sampling.
  The launcher now reuses the qualified shared V22 cache tree, including FlashInfer
  and Torch extensions.
- Automatic topology drawings lost stereo on four pilot structures. CoordGen plus
  exact stereo/atom-order round-trip checks fixed these. A full-index check of the
  basic drawing strategy then found 219 additional edge cases: accidental assignment
  of unspecified double bonds, macrocycle drawing reversals, and degenerate cage
  layouts. Deterministic depiction fallbacks resolved all 219. The corrected complete
  check passed all 1,763,929 structures in 570.443 seconds on eight CPU workers.
  These operations affect topology-only 2D depictions, never generated 3D arrays.
- Shard size estimates omitted SDF topology bytes. Estimates now include serialized
  topology records, and sealing enforces the actual 1.5 GB on-disk maximum.
- Slow SSH transfers exposed heavy TCP retransmission. Offload now uses four bounded
  parallel rsync transfers with lossless zstd wire compression, while retaining
  checksum verification, atomic publication, and returned receipts. Stored Zarr
  arrays remain uncompressed FP32.

The index, budgets, model weights, decoder, and pinned V22 generation implementation
were not changed. No structures or stereo assignments were removed to make SDF
writing succeed. The complete frozen index remains covered.

## Staged resources and evidence

Firebird checkout:

```text
/mnt/fs2/casf-chembl34/repos/casf-benchmark
branch: codex/final-generation
campaign: /mnt/fs2/casf-chembl34/final-generation/campaign
runtime: /mnt/fs2/casf-chembl34/final-generation/runtime-v22
staging receipt: /mnt/fs2/casf-chembl34/final-generation/STAGING_RECEIPT.json
```

The production campaign still contains 1,763,929 structures and 1,272,210,150 attempts,
with `campaign.json` SHA256
`abdd7f7e039db0896a474090c7f42e57b75c87184754c7a20cd1f4cb3fb90630`.
The original model/decoder paths and full hashes remain in
`deployment/final_generation/qwen_v22_8xb200.yaml`.

Durable evidence root on YSU:

```text
/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final-qualification
  v22-replay-20261130-a/REPLAY_REPORT.json
  v22-replay-20261130-a/COMPARISON.json
  v22-replay-20261130-a/TRANSFER_VERIFIED.json
  chembl34-qwen-v22-qualification-20261130-c/qualification_audit.json
  chembl34-qwen-v22-tail-20261130-a/qualification_audit.json
  topology_preflight_all_v4.json
  topology_preflight_all_v4_corrected.json
  worker-reports-c-original/
  worker-reports-c-resume/
  worker-reports-tail/
  worker-reports-memory65/
```

The historical replay backup was independently checked against every per-ligand NPZ
checksum at YSU: 1,000 ligands and 1,000,000 attempts verified. The corrected tier run
and tail run contain 20 sealed shards and 32,282,217 bytes in total. Their Firebird
source copies were reclaimed only after verified YSU publication; durable payloads
and receipts remain at the paths above. Earlier failed qualification artifacts are
retained separately for diagnosis.

Tests: **507 passed, 1 skipped, 2 known failures**. The two failures concern absent
bundled dashboard SQLite assets and their tables, not generation. All 40 focused
final-generation tests passed, including standard-Zarr reading, mixed Parquet shards,
parallel transfer, stereo edge cases, frozen contracts, and source staging.

## User's eight-GPU launch

Use [the production runbook](final_qwen_generation_runbook.md). Before submission,
restore a healthy eight-B200 node, ensure a reserved durable destination with at least
1 TB free, and start its YSU pull loop. The most recent snapshot had approximately
210 GiB free on fs1 and 490 GiB on fs2, but only 741 GiB on Weka. The SSH link was
congested: single-stream 4 MiB probes took 43–57 seconds. Parallel compressed shard
offload works, but should be monitored throughout generation and until fully drained.

On Firebird, after starting the final-run pull loop on YSU:

```bash
cd /mnt/fs2/casf-chembl34/repos/casf-benchmark
git pull --ff-only origin codex/final-generation
unset CASF_MAX_LIGANDS_PER_WORKER CASF_PREFLIGHT_ONLY
python3 scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-v4-final
```

This is the user's launch command; it was not executed during qualification. It
requests the unchanged eight-GPU production deployment and submits the 66-job array
at `%1` concurrency. Reuse its run ID only for recovery, and finish with the runbook's
complete coverage audit.

## Subsequent eight-GPU launch

At the user's request, production **job 0 only** was submitted on 2026-11-30 at
19:18:32 UTC as Slurm **10576_0**, using run ID `chembl34-qwen-v22-v4-final`.
It requests all eight B200s on one node. Jobs 1–65 have not yet been submitted:
the first job must pass the eight-worker generation/storage/transfer checks first.
The initial scheduler state was `PENDING / ReqNodeNotAvail`; all four eight-B200
nodes were DOWN/not responding, awaiting administrator activation. The continuous
YSU pull loop was started with four parallel transfers and its empty initial passes
succeeded. Queue and job logs are checked every 30 seconds during startup.

The generation checkout is pinned at
`64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`. Keep this checkout unchanged for
subsequent jobs and recovery of this run. Documentation commits made after launch
are not pulled into the active checkout: the immutable run manifest records its
source commit and rejects a changed generation checkout.

The latest destination snapshot during this launch had only about 673 GiB free on
YSU, and was decreasing because of other filesystem users. This first, 10-attempt
tier is bounded and fits; restore the runbook's 1 TB destination reserve before
queuing the remaining campaign. No production output existed at submission.

The user subsequently delegated submission of the remaining 65 jobs, continuous
monitoring, failure recovery, and final completion to the agent after job 0 passes.
Completion still means all scheduled attempts are terminal and durably recorded;
model/parser failures are retained, not topped up. Infrastructure failures are
recovered with the same frozen manifests and deterministic seeds.

As destination space continued to shrink, a YSU-side transfer guard was added without
changing the pinned generation checkout: the CLI/pull loop defaults to a 32 GB free
space floor, rechecks before each new shard, and defers copying below the floor.
The loop retries while source shards remain intact. Regression tests cover initial
exhaustion and exhaustion between shard discovery and copying. After this change,
the full suite has **510 passed, 1 skipped, and the same 2 dashboard-asset failures**.

The completion auditor now also accepts an explicit job selection (`--jobs 0` for
the first production gate). It checks exact scoped coverage against the original
frozen campaign without deriving or modifying any manifests, and marks partial
reports as `selected_jobs`. The final completion check still defaults to the entire
campaign. Regression tests cover missing unstarted jobs, mixed completed jobs, and
invalid selections. The latest full suite has **516 passed, 1 skipped, and the same
2 dashboard-asset failures**; all **49 final-generation tests pass**. These YSU-side
audit changes are not pulled into the active pinned generation checkout.

Read-only SSH concurrency probes were then run in both 4/8/16 and 16/8/4 order,
using four-MiB slices of the staged model, compression disabled, and a 0.2-second
connection-start stagger. Every stream completed with consistent slice digests:

| Concurrent streams | Forward MiB/s | Reverse MiB/s |
|---:|---:|---:|
| 4 | 1.120 | 0.876 |
| 8 | 1.563 | 1.979 |
| 16 | 3.033 | 3.268 |

The live final-run pull loop was selected to use 16 streams with a 64 GB destination
floor, allowing for at most 24 GB in flight at the 1.5 GB shard maximum. The four-stream
default remains available. These short, raw-SSH probes support the concurrency choice
but are not a sustained rsync/zstd production-shard benchmark; measure that once
production output appears. Full receipts/checksums remain mandatory before reclaim.
No model weights or generated arrays were changed by the probe.

Probe evidence is in `offload_concurrency_probe.json` and
`offload_concurrency_probe_reverse.json` under the final-run YSU directory.
`scripts/b200_final_generation/benchmark_offload.py` contains the reproducible
read-only probe. Latest tests: **519 passed, 1 skipped, the same 2 dashboard-asset
failures**; all **52 final-generation tests pass**.

The previous four-stream loop reported a shell parse error when stopped, because
its launcher had been edited while Bash was running it. The current launcher passed
`bash -n`; a single fresh loop was started with the 16-stream/64-GB overrides, and
its first pull pass succeeded and recorded both settings in `pull.log`. No production
output existed during this restart, and the pinned generation checkout was not
changed. Stop the loop before any future shell-launcher edits.

The exact staged V22 input encoder was subsequently checked on the complete campaign
without loading a generative model or allocating a GPU. `core.topology(row)` from
commit `b83a5137c8769c7d250f616da323a4f8fc3282f2` was called for every row, under
RDKit 2026.09.2 with modern stereo perception. This performs the actual vocabulary
check and graph/stereo/charge/explicit-H/atom-order round trip used by the worker.
Each gzip job file was checked against its frozen SHA256 before reading it.

All **1,763,929 inputs across 66 jobs passed with zero failures and zero new Qwen
attempts**. Job 0 took 147.511 seconds; the remaining jobs took 1,051.775 seconds,
using a single CPU process on the controller. No input row or scientific setting
was changed. To reproduce this CPU check, stream each hashed campaign CSV and call
the staged `core.topology(row)` under the same `firebird_env.sh` environment with
`CUDA_VISIBLE_DEVICES=''`; aggregate `(len(top.tokens) + 7) // 8 * 8` per job/rank.

The global maximum padded decoder width is **144**, with at most **18 cached widths**
on a worker. Job 0 ranks 2–3 have all 18 widths and its other ranks have 17, versus
10–11 in the small tier-0 qualification panel. The earlier full job-65 memory check
covered 8–9 widths and the same global maximum width of 144. The first eight-GPU
production job must still measure actual memory with all its cached shapes and
sampling active; this CPU audit is not a substitute for that GPU gate.

Durable reports are under the final-run YSU directory:
`decoder_width_coverage_job0.json` and `encoder_preflight_campaign.json`.

### First production startup on the activated node

Slurm **10576_0** started on `b200-8d` at **22:14:53 UTC on 2026-11-30**.
Read-only checks on the allocated node confirmed x86_64, eight distinct B200 UUIDs,
183,359 MiB per GPU, driver 580.178.04, both expected shared-filesystem identities,
and the unchanged pinned checkout. All eight model engines initialized and began
generation; approximately 148,000 of job 0's 243,885 structures had been processed
at the first post-start checkpoint. These progress counters are not durable
completion: the workers must seal their shards and produce completion reports,
and YSU must verify the transfer and scoped coverage audit.

One diagnostic Slurm step reported `No devices were found` because it requested
`--gres=none`; it did not affect the main generation step. Subsequent read-only GPU
queries used `--overlap --gres=gpu:b200:8 --gpu-bind=none` and saw all eight devices.
This diagnostic can leave a nonzero **DerivedExitCode** on the allocation; assess
the main worker step, batch exit code and eight completion reports separately.
Do not mistake that diagnostic exit code for a production sampling failure.

### Job 0 passed; remaining production submitted

The first production allocation completed with main/batch exit code **0:0** in
**804 seconds**. All eight workers completed on distinct B200s, with unchanged V22
and resolved-config hashes:

- structures: **243,885**; terminal attempts: **2,438,850**;
- accepted geometries: **2,416,491** (99.0832%);
- retained failures: **21,394 graph mismatches** and **965 parse errors**;
- minimum observed free VRAM: **21.8247%**, above the 5% floor;
- sealed/verified shards: **8**, totaling **1,184,959,077 bytes**;
- stored coordinate atom rows: **50,366,157**.

The YSU pull completed in **129.239 seconds** using the configured 16-stream cap
(eight shards were available). This is about 8.74 MiB/s of logical payload, not a
measurement of compressed wire bytes. Every shard passed checksum validation and
received its durable destination receipt. The scoped completion audit `--jobs 0`
passed, and an independent standard Zarr 3.2.1 read checked all coordinate rows for
finite float32 values and all 2,438,850 attempt coordinate offsets/counts for exact
consistency. Only then were all eight verified source copies reclaimed; YSU retains
the complete payload. Completion reports and `job-0000-completion_audit.json` are in
the final-run YSU directory.

After these gates passed, jobs **1–65** were submitted under the same immutable run
ID as Slurm array **10615**, expression **`1-65%1`**. Task **10615_1** started on
`b200-8d` at **22:32:39 UTC on 2026-11-30**. Do not submit this array again.
The generation checkout remains pinned at `64c7a1e4b`; no scientific setting,
campaign row, index or generation code changed after qualification. The YSU pull
loop remains active with the 64 GB destination floor. Continuous monitoring,
same-run-ID infrastructure recovery and the final full-campaign audit remain to
be completed. The small-tier storage result is not a full-campaign size forecast;
destination capacity is still below the recommended reserve and must be monitored.

After source reclamation, the pinned native `completed_ligands()` recovery path was
also checked directly on the controller, without allocating a GPU or sampling.
Verified receipts recovered all **243,885** job-0 identities with exact per-rank
counts (30,486 for ranks 0–4; 30,485 for ranks 5–7), using **zero new Qwen attempts**.
`job-0000-post-reclaim-recovery.json` in the final-run YSU directory records this
additional production-receipt check. This was a read-only recovery-path check, not
a second production submission.

### First 20-million-attempt job completed

Task **10615_1** completed with exit code **0:0** in **48 minutes 3 seconds** on
`b200-8d`. Its eight completion reports passed count, unique-GPU and memory-floor
checks: **200,000 structures**, **20,000,000 attempts**, **19,866,756 accepted
geometries**, **128,203 graph mismatches** and **5,041 parse errors**. Minimum free
VRAM was **33.5526%**; eight shards were sealed. Reports are copied to the final-run
YSU `control/job-0001` directory. At this checkpoint, transfer and durable coverage
audits for job 1 are still pending; do not count its in-flight copies as verified.

The serialized array advanced automatically to **10615_2** at **23:20:50 UTC on
2026-11-30**, retaining the same run ID, checkout and eight-GPU allocation policy.
No production infrastructure failure or generation-code change has been needed.
Weka free space had fallen to approximately 167 GiB; the live transfer floor stays
at 64 GB, both source spools retain their floors, and alternate `/data` destination
use is still awaiting the user's answer.

### Jobs 0–2 durable; 800-attempt tier started

All eight job-1 shards passed transfer verification: **6,075,124,775 bytes** in
**587.791 seconds**, about 9.86 MiB/s logical payload with the configured 16-stream
cap. Standard Zarr 3.2.1 reads checked all **20,000,000** attempt coordinate joins
and all stored float32 coordinates for finiteness. No storage or generation defect
was found.

Task **10615_2** completed with exit code **0:0** in **10 minutes 49 seconds**:
**18,893 structures**, **1,889,300 attempts**, **1,872,570 accepted geometries**,
**15,720 graph mismatches** and **1,010 parse errors**. Minimum free VRAM was
**15.7111%**. Its eight shards (**873,639,774 bytes**) passed verified transfer and
all-attempt standard-Zarr coordinate checks. Their acknowledged source copies were
reclaimed by the next job's daemon.

Cumulative scoped coverage `--jobs 0 1 2` passed: **462,778 unique structures**,
**24,328,150 terminal attempts**, **24,155,817 accepted geometries**, **172,333
retained failures**, **567,088,299 coordinate atom rows**, and **24 verified shards**
totaling **8,133,723,626 bytes**. This is still a partial campaign, not a full-run
completion claim. Durable evidence is `jobs-0000-0002-completion_audit.json` and
`jobs-0000-0002-production_checkpoint.json` under the final-run YSU directory.

Task **10615_3** started at **23:31:55 UTC on 2026-11-30** on the same node, with
numeric allocation ID **10638**. This begins the 800-attempt tier: 25,000 structures
and 20,000,000 attempts in this job. Resolve numeric IDs using `scontrol show job
ARRAY_TASK` before overlapping diagnostics; they are allocated lazily and are not
necessarily consecutive with earlier tasks. Sampling settings and the pinned
generation checkout remain unchanged. Destination capacity is still the outstanding
operational concern; no production infrastructure retry has been necessary.

### First 800-attempt job completed

Task **10615_3** completed with exit code **0:0** in **38 minutes 12 seconds**.
All eight reports passed counts, unique-GPU and memory checks: **25,000 structures**,
**20,000,000 attempts**, **19,746,386 accepted geometries**, **246,367 graph
mismatches** and **7,247 parse errors**. Each rank used the intended two-ligand group
size. Minimum free VRAM was **37.5665%**, and eight shards were sealed. Completion
reports are copied to YSU `control/job-0003`; transfer and durable coverage checks
are still pending at this checkpoint.

Task **10615_4** started at **00:10:22 UTC on 2026-12-01**, on the same node with
numeric allocation ID **10721**. The pinned source and scientific settings remain
unchanged. Weka had approximately 127 GiB free; the transfer and source free-space
floors remain enforced, and alternative destination approval is still pending.

Job 3 subsequently passed verified transfer of all **eight shards** totaling
**4,195,598,364 bytes**. Standard Zarr 3.2.1 reads checked every stored coordinate
for finite float32 values and all **20,000,000** attempt offsets/counts. The returned
receipts allowed the source daemon to reclaim all eight acknowledged copies.

Cumulative `--jobs 0 1 2 3` coverage passed: **487,778 structures**, **44,328,150
terminal attempts**, **43,902,203 accepted geometries**, **425,947 retained
failures**, **896,561,903 coordinate atom rows**, and **32 verified shards** totaling
**12,329,321,990 bytes**. Evidence is saved as
`jobs-0000-0003-completion_audit.json` and
`jobs-0000-0003-production_checkpoint.json`. This remains a partial campaign;
**1,227,882,000 scheduled attempts are still outstanding**, including active job 4.
No infrastructure retry or numerical-generation change has been necessary.

### Second 800-attempt job completed

Task **10615_4** completed with exit code **0:0** in **44 minutes 6 seconds**.
Eight reports passed counts, unique-GPU, intended group size and memory checks:
**25,000 structures**, **20,000,000 attempts**, **19,815,150 accepted geometries**,
**180,032 graph mismatches**, **4,818 parse errors**, and minimum free VRAM
**35.0305%**. Eight shards were sealed and are transferring. The original reports
are copied to YSU `control/job-0004` and the generation-only gate is recorded as
`job-0004-generation_gate.json`; durable coverage for job 4 is still pending.

Task **10615_5** started at **00:54:56 UTC on 2026-12-01**, with numeric allocation
ID **10795** on the same node. A fresh controller check confirmed the generation
checkout is still exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`. No infrastructure
retry has been needed. Weka had approximately 103 GiB free; configured floors remain
enforced and alternate-destination approval is still pending.

Job 4's eight shards subsequently passed verified offload: **5,039,099,106 bytes**.
The reusable YSU-only `coordinate_audit` command then passed jobs **0–4** together:
**512,778 unique structures**, **64,328,150 terminal attempts**, **63,717,353 accepted
geometries**, **610,797 retained failures**, **1,296,277,891 coordinate atom rows**,
and **40 verified shards** totaling **17,368,421,096 bytes**. Evidence is
`jobs-0000-0004-coordinate_audit.json` (with paired `-coverage.json`) and
`jobs-0000-0004-production_checkpoint.json`. Job 5 remains active; **1,207,882,000
scheduled attempts** remain beyond this durable checkpoint.

The new verifier makes the prior independent checks reproducible and strengthens
them with every attempt's ligand ID/order, per-ligand attempt IDs, atom counts,
success/failure summaries and coordinate starts. It uses standard Zarr 3.2.1,
processes bounded shards, verifies payload checksums, and records its source-file
SHA256. Regression tests caught an initially incorrect verifier assumption that
zero-success ensemble starts were zero; they are correctly **null** in the existing
storage contract. The verifier was corrected, not the generated data, and the
complete production snapshot passed the corrected command.

Latest validation: **533 passed, 1 skipped, and the same 2 dashboard-asset/table
failures** in the full suite; all **66 final-generation tests pass**. Fourteen new
cases cover selected scopes, empty/all-failure stores, mixed ligand boundaries, and
transport-valid but inconsistent IDs, statuses, offsets, counts or ensemble fields.
No numerical generation code, frozen input or active Firebird checkout was changed.

### Third 800-attempt job completed

Task **10615_5** completed with exit code **0:0** in **46 minutes 57 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,830,279 accepted geometries**,
**164,382 graph mismatches**, **5,337 parse errors** and **2 no-span outputs**.
All eight reports passed identity, count and two-ligand grouping checks. Minimum
free VRAM was **34.3183%**. Eight shards were sealed and are transferring; original
reports are copied to YSU `control/job-0005`. `no_span` is a recorded terminal model
output failure, not an infrastructure failure or a reason to top up attempts.

Task **10615_6** started at **01:41:56 UTC on 2026-12-01**, on the same node with
numeric allocation ID **10873**. The source checkout, frozen campaign and scientific
settings remain unchanged. Weka had about 75 GiB free during this transition; its
64 GB transfer floor and both source-spool floors remain enforced. Overflow storage
approval is still pending; the large source buffers allow bounded generation to
continue if the destination floor later defers transfers.

Job 5's eight shards subsequently passed verified transfer (**5,439,747,321 bytes**)
and the standard-reader audit, including all 20,000,000 attempt identities,
per-ligand summaries, coordinate joins and finite float32 values. Its raw no-span
failure records remain intact; no attempts were topped up. Acknowledged source
copies were reclaimed.

Cumulative `--jobs 0 1 2 3 4 5` coverage passed: **537,778 structures**, **84,328,150
terminal attempts**, **83,547,632 accepted geometries**, **780,518 recorded
failures**, **1,728,895,975 coordinate atom rows**, and **48 verified shards** totaling
**22,808,168,417 bytes**. Evidence is `job-0005-coordinate_audit.json`,
`jobs-0000-0005-completion_audit.json` and
`jobs-0000-0005-production_checkpoint.json`. This is still partial coverage;
**1,187,882,000 scheduled attempts** remain beyond the durable checkpoint, including
active job 6. No production infrastructure retry has been needed.

### Destination capacity guard reached

At approximately **02:23 UTC on 2026-12-01**, the YSU pull correctly deferred new
copies: its log reported **63,910,174,720 free bytes**, below the configured
**64,000,000,000-byte** threshold. The loop remains alive and retries; no unverified
source shard is deleted. This is expected capacity backpressure, not a generation
code failure. Job 6 remained healthy, with approximately **209 GiB on fs1** and
**498 GiB on fs2** available for bounded source spooling.

A fresh read-only check found **366 GiB** free at the writable `/data/mbedrosian`
share. Overflow placement remains unapproved; the user's choice was requested again
as Weka approached its threshold. No alternate volume, ephemeral root filesystem,
or nearly-full home directory has been used for generated payloads. Keep all hard
floors unchanged. Full durable offload cannot be claimed without approved capacity
or sufficient space returning on Weka.

### Fourth 800-attempt job completed; output retained at source

Task **10615_6** completed with exit code **0:0** in **48 minutes 26 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,870,683 accepted geometries**,
**125,076 graph mismatches**, **4,241 parse errors**, and minimum free VRAM
**34.2845%**. Eight reports passed the same GPU identity, budget and group-size
checks and are copied to YSU `control/job-0006`.

An independent CPU-only invocation of the pinned native `validate_shard()` on the
controller verified all eight sealed source payloads and checksums: **5,786,219,549
bytes**, exact 25,000/20,000,000 counts and matching success/failure totals. This is
**source validation, not verified YSU offload**. All eight copies remain intact on
fs1, without destination receipts or source reclamation. The transfer guard continues
to defer copying below the unchanged 64 GB threshold.

Task **10615_7** started at **02:30:26 UTC on 2026-12-01** on the same node, numeric
allocation ID **10932**. Generation has completed jobs 0–6 (562,778 structures,
104,328,150 terminal attempts), but the durable YSU checkpoint is still jobs 0–5
(537,778 structures, 84,328,150 attempts). Do not conflate these states. All remaining
array jobs are submitted; no infrastructure retry or numerical-generation change has
been needed. Storage placement approval is still pending.

### Automatic recovery after destination headroom returned

At **02:51 UTC on 2026-12-01**, unrelated filesystem activity restored Weka to
approximately **125 GiB free**. The existing pull loop resumed automatically at the
same destination, with the same 64 GB threshold and no alternate volume. All eight
held job-6 shards were verified, receipted and reclaimed; no generation was repeated.

`job-0006-coordinate_audit.json` passed all 20,000,000 attempts, including exact
identity/order, per-ligand summaries, coordinate joins and finite float32 arrays.
Cumulative `--jobs 0 1 2 3 4 5 6` coverage passed: **562,778 structures**,
**104,328,150 terminal attempts**, **103,418,315 accepted geometries**, **909,835
recorded failures**, **2,191,131,420 coordinate atom rows**, and **56 verified shards**
totaling **28,594,387,966 bytes**. Evidence is the job-6 coordinate audit,
`jobs-0000-0006-completion_audit.json` and
`jobs-0000-0006-production_checkpoint.json`. This is partial coverage: **1,167,882,000
scheduled attempts** remain beyond the durable checkpoint, including active job 7.
All data stayed in the original approved storage paths, and no floor or scientific
setting was changed. Additional full-campaign capacity remains an outstanding concern.

### Fifth 800-attempt job completed

Task **10615_7** completed with exit code **0:0** in **50 minutes 39 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,880,795 accepted geometries**,
**114,807 graph mismatches** and **4,398 parse errors**. All eight completion reports
passed identity, budget, group-size and distinct-GPU checks; minimum free VRAM was
**33.9561%**. The original reports are copied to YSU `control/job-0007`, and the
generation-only gate is `job-0007-generation_gate.json`. Eight sealed shards are
transferring; destination coordinate/identity checks and durable coverage remain
pending for this job.

Task **10615_8** started at **03:21:21 UTC on 2026-12-01**, on the same node with
numeric allocation ID **10987**. The active native checkout remains exactly
`64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`. Generation has completed jobs 0–7
(587,778 structures and 124,328,150 attempts), while the durable YSU checkpoint is
still jobs 0–6 (562,778 structures and 104,328,150 attempts). Weka had approximately
105 GiB free at the transition and the existing pull loop is active. All storage
floors and scientific settings remain unchanged; no infrastructure retry is needed.

Job 7's eight shards subsequently passed verified transfer (**6,063,576,655 bytes**)
and the standard-reader audit, including all 20,000,000 attempt identities,
per-ligand summaries, coordinate offsets/counts and finite float32 values. All
acknowledged source copies were reclaimed. A fresh overlapping GPU diagnostic on
job 8 confirmed all eight B200s loaded and active; its workload continues normally.

Cumulative `--jobs 0 1 2 3 4 5 6 7` coverage passed: **587,778 structures**,
**124,328,150 terminal attempts**, **123,299,110 accepted geometries**, **1,029,040
recorded failures**, **2,676,609,553 coordinate atom rows**, and **64 verified shards**
totaling **34,657,964,621 bytes**. Evidence is `job-0007-coordinate_audit.json`,
`jobs-0000-0007-completion_audit.json` and `jobs-0000-0007-production_checkpoint.json`.
This remains partial coverage: **1,147,882,000 scheduled attempts** remain beyond
the durable checkpoint, including active job 8. No numerical settings, index,
storage floors or native generation source were changed.

### Sixth 800-attempt job completed; transfer burst recovery

Task **10615_8** completed with exit code **0:0** in **52 minutes 53 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,882,086 accepted geometries**,
**113,225 graph mismatches** and **4,689 parse errors**. All eight reports passed
the same identity, budget, group-size and distinct-GPU checks; minimum free VRAM
was **33.5362%**. Original reports are copied to YSU `control/job-0008`, and the
generation-only gate is `job-0008-generation_gate.json`.

The writer's size target split each worker's output, producing **16 shards**, not
eight. The former 16-stream pull encountered three SSH/rsync exit-255 connection
resets during this larger burst. Thirteen shards still completed verified transfer
(**5,539,969,990 bytes**) and their acknowledged source copies were reclaimed.
The other three remained at source and passed an independent native checksum check:
**806,122,843 bytes**. Its report is `job-0008-retained_source_validation.json`.
All 16 payloads are accounted for (**6,346,092,833 bytes**), but this is not yet
full verified YSU coverage or a passing standard-reader job-8 coordinate audit.

At **04:17 UTC**, Weka fell below the unchanged **64,000,000,000-byte** transfer
floor again. The operator requested a clean stop through `STOP_PULL`, let the active
pass finish and the old loop exit, checked the existing launcher with `bash -n`,
removed the stop marker, and started exactly one replacement at **04:20 UTC** with
**eight streams** and the same floor. Its first pass correctly deferred copying at
**58,197,086,208 free bytes**. SSH admission saturation is suspected from the burst
resets; effective server limits were not established or changed. The reduced cap
still needs sustained confirmation once destination headroom returns. No generation
was repeated, no native source changed, and no incomplete source data was deleted.

Task **10615_9** started at **04:14:21 UTC on 2026-12-01** on the same node,
numeric allocation ID **11028**, and is generating without runtime errors.
Generation has completed jobs 0–8 (**612,778 structures**, **144,328,150 attempts**),
while the full-job durable checkpoint remains jobs 0–7 (**587,778 structures**,
**124,328,150 attempts**). Source buffers had approximately **208/490 GiB** free.
The writable `/data/mbedrosian` share had about **362 GiB** free, but remains unused
pending the user's explicit placement choice. Protected source spooling and
monitoring continue while the original destination waits for capacity.

### Seventh 800-attempt job completed; retained source coverage verified

Task **10615_9** completed with exit code **0:0** in **55 minutes 34 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,884,269 accepted geometries**,
**109,072 graph mismatches** and **6,659 parse errors**. Eight reports passed the
same identity, frozen per-rank budget, distinct-GPU and group-size checks. Minimum
free VRAM was **32.5381%**. Reports are copied to YSU `control/job-0009`.

An independent CPU-only check in the pinned native environment validated all
**16 sealed source shards** and checksums: **6,638,792,184 bytes**. It verified the
frozen campaign and job-file hashes, matched the complete ligand-ID set and each
ligand's assigned rank to the original CSV, required exactly 800 terminal attempts
per ligand, and reconciled payload success/failure counts with the worker reports.
Evidence is `job-0009-source_validation.json` and `job-0009-generation_gate.json`.
This is source validation, not verified YSU offload or a standard-reader destination
coordinate audit. All sixteen copies remain intact, without destination receipts.

Task **10615_10** started at **05:10:21 UTC on 2026-12-01** on the same node,
numeric allocation ID **11075**. The generation checkout remains pinned at
`64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`; no generation retry or numerical change
has been needed. Generation has completed jobs 0–9 (**637,778 structures**,
**164,328,150 terminal attempts**). Full-job YSU coverage remains jobs 0–7
(**587,778 structures**, **124,328,150 attempts**), plus thirteen individually
verified job-8 shards. The nineteen still-held job-8/job-9 shards total
**7,444,915,027 bytes**. Source buffers had about **202/486 GiB** free, while Weka
had about **24 GiB**. The single eight-stream loop remains alive and correctly
defers new copies below the unchanged 64 GB floor. Alternate placement remains
unapproved; source spooling and failure monitoring continue.

### Second automatic capacity recovery; eight-stream transport confirmed

Weka approached full at approximately **05:40 UTC**, while the source guards kept
all unacknowledged payloads intact and GPU generation continued. External filesystem
activity subsequently restored destination headroom above the unchanged 64 GB floor
at approximately **05:45 UTC**. The existing eight-stream loop resumed on the
original Weka destination; no alternate share was used and no generation repeated.

A single complete pass transferred all **19 held shards**, **7,444,915,027 bytes**,
in **491.122 seconds**: an average **14.46 MiB/s logical payload rate**, including
verification and acknowledgments, not a measurement of compressed wire traffic.
There were no new SSH-reset/rsync errors after recovery. Its original transfer
report and incident check are saved as `eight_stream_recovery_report.json`.
Acknowledged source copies were reclaimed by approximately **05:55 UTC**. This
provides sustained production confirmation for the reduced eight-stream cap.

`jobs-0008-0009-coordinate_audit.json` then passed all **40,000,000 attempts** across
both jobs and 32 shards, including exact identities, summaries, coordinate joins and
finite float32 values. Cumulative `--jobs 0 1 2 3 4 5 6 7 8 9` coverage passed:
**637,778 structures**, **164,328,150 terminal attempts**, **163,065,465 accepted
geometries**, **1,262,685 recorded failures**, **3,716,588,090 coordinate atom rows**,
and **96 verified shards** totaling **47,642,849,638 bytes**. Evidence is the combined
coordinate audit, `jobs-0000-0009-completion_audit.json` and
`jobs-0000-0009-production_checkpoint.json`.

Job 10 continues on eight B200s without runtime errors; all remaining jobs are
already queued. **1,107,882,000 scheduled attempts** remain beyond this durable
checkpoint, including that active job. Weka had approximately **84 GiB** free near
05:58 UTC, below the full-dataset reserve. No numerical source, scientific policy,
index or storage floor changed; alternate placement remains unused/unapproved.

### Eighth 800-attempt job completed and durably verified

Task **10615_10** completed with exit code **0:0** in **57 minutes 27 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,912,186 accepted geometries**,
**82,564 graph mismatches**, **5,249 parse errors** and **1 no-span output**.
Eight reports passed frozen per-rank budget, identity, group-size and distinct-GPU
checks; minimum free VRAM was **33.3769%**. The no-span result is a recorded terminal
model output failure, not an infrastructure failure or a reason to top up attempts.
Reports are copied to YSU `control/job-0010`; the generation-only snapshot is
`job-0010-generation_gate.json`.

All **16 shards** subsequently passed verified offload (**7,022,818,989 bytes**)
and `job-0010-coordinate_audit.json`, including all 20,000,000 attempt identities,
per-ligand summaries, coordinate offsets/counts and finite float32 values. The
eight-stream loop completed both the eight large shards and eight tails successfully;
acknowledged source copies were reclaimed. Neither source-floor nor destination-floor
checks were relaxed.

Cumulative `--jobs 0 1 2 3 4 5 6 7 8 9 10` coverage passed: **662,778 structures**,
**184,328,150 terminal attempts**, **182,977,651 accepted geometries**, **1,350,499
recorded failures**, **4,281,128,943 coordinate atom rows**, and **112 verified shards**
totaling **54,665,668,627 bytes**. Evidence is the job-10 coordinate audit,
`jobs-0000-0010-completion_audit.json` and
`jobs-0000-0010-production_checkpoint.json`. **1,087,882,000 scheduled attempts**
remain beyond this partial checkpoint.

Task **10615_11** started at **06:07:56 UTC on 2026-12-01** on the same node,
numeric allocation ID **11125**, and has begun generating without runtime errors.
The active native checkout remains exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`.
No generation retry or numerical change has been needed. Weka had approximately
**73 GiB** free near 06:12 UTC; the full-run reserve remains unmet, and alternate
placement remains unused/unapproved. Continue watching live capacity and all jobs.

At **06:42 UTC**, external filesystem activity restored Weka to approximately
**545 GiB free**, materially improving headroom on the original destination. The
existing eight-stream loop remains active; no alternate placement, file deletion by
this operator, generation retry, source change or floor adjustment was required.
Job 11 was healthy at **13,652 processed structures**. This is a live capacity
snapshot, not a reservation against other users or proof of full-campaign completion.

By **06:47 UTC**, Weka headroom had increased to approximately **2,291 GiB**, above
the recommended full-run reserve. The original approved destination is currently
adequate for the storage estimate; alternate placement is not currently needed.
Job 11 was healthy at **15,906 processed structures**, with all eight workers
reporting and no runtime errors or sealed-shard backlog. Keep monitoring because
shared free space is not reserved. No alternate volume, generation setting, native
source or safety floor was changed.

### Ninth 800-attempt job completed; slow bulk transport investigated

Task **10615_11** completed with exit code **0:0** in **1 hour 1 minute 28 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,898,462 accepted geometries**,
**94,979 graph mismatches** and **6,559 parse errors**. Eight completion reports
passed the same frozen identity, per-rank budget, distinct-GPU and group-size checks.
Minimum free VRAM was **31.7146%**. Reports are copied to YSU `control/job-0011`;
the generation-only snapshot is `job-0011-generation_gate.json`.

All **16 retained source shards**, **7,427,544,705 bytes**, passed an independent
native checksum and frozen CSV ligand/rank-coverage check. Payload attempt,
success/failure and worker-report totals reconciled exactly. The report is
`job-0011-source_validation.json`. This is source validation, not a passing YSU
offload or standard-reader destination coordinate audit.

The eight-stream transfer process remained alive, but bulk throughput fell sharply.
Seven partial copies advanced **114,294,784 bytes over 103.096 seconds**, roughly
1 MiB/s aggregate. Source-local reads of 4 MiB took **4–5 ms** on both spools.
An SSH read/discard probe from fs1 did not finish 4 MiB within 30 seconds; the fs2
probe completed 4 MiB in **27.786 seconds** (**0.144 MiB/s**). Neither probe wrote
payloads to Weka. Sender TCP observations showed **2–3-segment congestion windows**
and approximately **15–16% retransmitted bytes**, with no source-interface qdisc
drops. These observations locate degradation in the network/SSH path, but do not
establish its underlying cause.

Local session memory was near a 65 GiB cgroup limit, mostly reclaimable file cache
and slab. However, current memory-pressure averages and TCP memory/drop counters
were zero, and the memory-max event counter did not rise during inspection. That
did not establish memory pressure as the cause. No cache eviction, memory-limit,
global TCP or SSH-daemon change was made. A client-only `IPQoS=none` probe also
did not improve throughput (1 MiB in **16.445 seconds**) and was not persisted.
Diagnostic interpretation used the
[Linux cgroup-v2 documentation](https://docs.kernel.org/admin-guide/cgroup-v2.html).

Evidence is saved in `job-0011-transport_diagnosis.json` and the bounded fs1/fs2
read-only probe reports. The administrator path check was requested through the
user. Preserve resumable partial copies and all unacknowledged source payloads;
do not repeat generation or change the scientific/storage contract to hide slow I/O.

Task **10615_12** started at **07:09:27 UTC on 2026-12-01** on the same node,
numeric allocation ID **11172**, and is generating normally on all eight GPUs.
Generation has completed jobs 0–11 (**687,778 structures**, **204,328,150 attempts**),
while full-job YSU coverage remains jobs 0–10 (**662,778 structures**,
**184,328,150 attempts**). Weka still has over 2 TiB free; source buffers remain
ample. No generation retry, numerical source change or safety-floor adjustment
has been needed.

### Tenth full 800-attempt job completed; smaller tail started

Task **10615_12** completed with exit code **0:0** in **1 hour 6 minutes 23 seconds**:
**25,000 structures**, **20,000,000 attempts**, **19,908,172 accepted geometries**,
**84,173 graph mismatches** and **7,655 parse errors**. Eight completion reports
passed frozen per-rank budget, identity, group-size and distinct-GPU checks; minimum
free VRAM was **31.1485%**. Reports are copied to YSU `control/job-0012`, and the
generation-only snapshot is `job-0012-generation_gate.json`.

All **16 retained source shards**, **8,013,358,447 bytes**, passed an independent
native checksum and frozen CSV ligand/rank-coverage check. Payload attempt and
success/failure totals reconciled with the reports. Evidence is
`job-0012-source_validation.json`. This is source validation, not YSU offload or a
standard-reader destination coordinate audit. No generation was repeated.

Generation has completed jobs 0–12: **712,778 structures**, **224,328,150 terminal
attempts**, **222,784,285 accepted geometries** and **1,543,865 recorded failures**.
The full-job YSU checkpoint remains jobs 0–10: **662,778 structures** and
**184,328,150 attempts**. Jobs 11/12 retain **32 source shards**, totaling
**15,440,903,152 bytes**. Bulk SSH is still progressing slowly; source buffers remain
ample and Weka has over 2 TiB free. Do not conflate generated-at-source and durable
destination coverage.

Task **10615_13** started at **08:15:57 UTC on 2026-12-01** on the same node,
numeric allocation ID **11217**. This is the final 800-attempt tail: **16,345
structures and 13,076,000 attempts**, with 2,044 ligands on rank 0 and 2,043 on each
other rank. All eight workers have begun generation without runtime errors. A fresh
overlapping GPU diagnostic showed approximately **33–37 GiB free per B200** during
the larger-width workload; keep watching the enforced floor and final per-worker
minimum-memory reports. The native checkout remains pinned at
`64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`; no scientific setting or safety floor
was changed. After this tail, jobs 14–65 cover the 1,000-attempt tier.

At approximately **08:44 UTC**, a bounded read-only source-file concurrency probe
ran alongside production transfers, using 1 MiB per stream and 0.5-second start
staggering. Eight streams completed **8/8**, with **0.528 MiB/s** of probe payload;
sixteen completed **14/16**, with two 30-second timeouts and **0.444 MiB/s** of
completed probe payload. Timed-out streams may have received partial bytes, which
the probe does not count as completed. These short, overlapping measurements do
not establish pure link capacity, but provide no basis to raise the production
cap. Keep eight streams; no persistent transport setting changed. The full report
is `job11-lossy-path-concurrency-probe.json`. Generation remains healthy, and the
seven first large job-11 copies have now completed verified transfer/reclaim;
remaining source data is preserved.

### Final 800-attempt tail completed; 1,000-attempt tier started

Task **10615_13** completed with exit code **0:0** at **09:10:18 UTC on 2026-12-01**
in **54 minutes 21 seconds**. Its smaller frozen budget was **16,345 structures and
13,076,000 terminal attempts**. The eight reports reconcile exactly: **12,925,801
accepted geometries**, **136,369 graph mismatches**, **13,787 parse errors** and
**43 no-span outputs**. These are terminal model-output failures, retained without
top-ups or geometry repair. All frozen per-rank counts, configuration/source hashes,
group-size, no-postprocessing and distinct-GPU checks passed. Minimum free VRAM was
**18.0115%**, above the enforced floor. Eight sealed shards are awaiting transfer;
reports are copied to YSU `control/job-0013` and summarized in
`job-0013-generation_gate.json`.

All eight retained source shards, **6,191,380,055 bytes**, independently passed
native checksums and frozen CSV ligand/rank coverage. Payload counts reconcile
with all eight completion reports. Evidence is `job-0013-source_validation.json`;
this does not replace verified transfer or a standard-reader YSU coordinate audit.

Generation is complete through job 13: **729,123 structures**, **237,404,150 terminal
attempts**, **235,710,086 accepted geometries** and **1,694,064 recorded failures**.
Full-job destination durability remains jobs 0–10 (**662,778 structures**,
**184,328,150 attempts**). By 09:07 UTC, verified transport had completed/reclaimed
14/16 job-11 shards, **6,499,368,552 bytes**; its remaining two and all sixteen
job-12 shards were preserved. Do not equate partial receipts with full-job coverage.
Weka still has over 2 TiB free and source buffers remain ample.

Task **10615_14** started at **09:10:21 UTC** on `b200-8d`, numeric allocation
**11403**, beginning the 1,000-attempt tier: **20,000 structures and 20,000,000
attempts**, 2,500 structures per rank. The existing array already contains jobs
14–65 with one eight-GPU allocation at a time. No generation retry, numerical code
change, index alteration, storage-floor relaxation or alternate placement was needed.

### First 1,000-attempt-tier job passed

Task **10615_14** completed with exit code **0:0** at **09:46:02 UTC on 2026-12-01**
in **35 minutes 41 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,732,896 accepted geometries**, **256,421 graph mismatches** and **10,683 parse
errors**. All eight completion reports passed frozen configuration/source hashes,
per-rank budgets, no-postprocessing, group-size and distinct-GPU checks. Minimum
free VRAM was **36.8445%**. Reports are copied to YSU `control/job-0014` and
summarized in `job-0014-generation_gate.json`.

All **eight retained source shards**, **4,054,723,525 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Their attempts and
success/failure counts reconcile with the reports. Evidence is
`job-0014-source_validation.json`. They are awaiting verified offload and a
standard-reader YSU coordinate audit; source validation is not destination durability.

Generation is complete through job 14: **749,123 structures**, **257,404,150 terminal
attempts**, **255,442,982 accepted geometries** and **1,961,168 recorded failures**.
The full-job YSU checkpoint remains jobs 0–10 (**662,778 structures**,
**184,328,150 attempts**). Network transfers remain slow but active, with source
data and resumable partial copies preserved. Weka has over 2 TiB free and source
buffers remain ample; all floors and the eight-stream cap remain unchanged.

Task **10615_15** started at **09:46:17 UTC** on `b200-8d`, numeric allocation
**11408**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 15–65
are already queued with only one eight-GPU allocation at a time. No generation
retry, numerical code change, index modification or alternate placement was needed.

### Job 11 is durable; second 1,000-attempt-tier job passed

By approximately **10:24 UTC**, all sixteen job-11 shards had completed verified
offload: **7,427,544,705 bytes**. Their acknowledged source copies were reclaimed;
an independent source inventory found none remaining. The standard-reader
`job-0011-coordinate_audit.json` passed checksums, all **20,000,000** attempt joins,
per-ligand identities/summaries and finite float32 coordinates. Its **597,149,108
coordinate atom rows** reconcile with cumulative coverage.

The cumulative jobs 0–11 completion audit passed: **687,778 structures**,
**204,328,150 attempts**, **202,876,113 accepted geometries**, **1,452,037 recorded
failures**, **4,878,278,051 coordinate atom rows**, **128 shards** and
**62,093,213,332 bytes**. Evidence is `job-0011-coordinate_audit.json`,
`jobs-0000-0011-completion_audit.json` and `jobs-0000-0011-production_checkpoint.json`.
This is a partial gate; **1,067,882,000** scheduled attempts remain beyond it.

Task **10615_15** completed with exit code **0:0** at **10:26:03 UTC on 2026-12-01**
in **39 minutes 46 seconds**: **20,000 structures**, **20,000,000 attempts**,
**19,771,564 accepted geometries**, **222,373 graph mismatches**, **6,062 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, budget, no-postprocessing, group-size and distinct-GPU checks. Minimum free
VRAM was **31.9906%**. Reports are copied to YSU `control/job-0015` and summarized
in `job-0015-generation_gate.json`.

All eight retained source shards, **4,808,811,295 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage, with counts matching
the completion reports. Evidence is `job-0015-source_validation.json`. Source
validation does not replace verified offload or destination coordinate checks.
Generation is now complete through job 15: **769,123 structures**, **277,404,150
terminal attempts**, **275,214,546 accepted geometries** and **2,189,604 recorded
failures**. The durable full-job YSU checkpoint is jobs **0–11**.

Task **10615_16** started at **10:26:17 UTC** on `b200-8d`, numeric allocation
**11421**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 16–65
remain queued with one eight-GPU allocation at a time. The native checkout was
rechecked clean at exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`. Slow network
transfers continue with source protection intact; no generation retry, numerical
source change, index alteration, storage-floor relaxation or alternate placement
was required. Weka still had over 2 TiB free at this checkpoint.

### Third 1,000-attempt-tier job passed

Task **10615_16** completed with exit code **0:0** at **11:08:09 UTC on 2026-12-01**
in **41 minutes 52 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,767,224 accepted geometries**, **226,476 graph mismatches** and **6,300 parse
errors**. All eight reports passed the frozen configuration/source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**31.8652%**. Reports are copied to YSU `control/job-0016` and summarized in
`job-0016-generation_gate.json`.

All eight retained source shards, **5,126,137,357 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Attempts and
success/failure counts reconcile with the worker reports; evidence is
`job-0016-source_validation.json`. Verified offload and standard-reader destination
coordinate checks remain pending.

Generation is complete through job 16: **789,123 structures**, **297,404,150 terminal
attempts**, **294,981,770 accepted geometries** and **2,422,380 recorded failures**.
The full-job YSU checkpoint remains jobs 0–11 (**687,778 structures** and
**204,328,150 attempts**); partial offloads of later jobs do not change that gate.
All remaining **974,806 structures** have 1,000-attempt budgets. No generation
retry, numerical source change, index alteration or safety-floor relaxation was
needed. The single pull loop and read-only monitor were both confirmed alive;
all active partial transfers continue growing despite the degraded network path.

Task **10615_17** started at **11:08:17 UTC** on `b200-8d`, numeric allocation
**11437**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 17–65
are already queued with only one eight-GPU allocation at a time. Weka still has
over 2 TiB free and source buffers remain ample. No alternate placement was used.

### Fourth 1,000-attempt-tier job passed

Task **10615_17** completed with exit code **0:0** at **11:51:51 UTC on 2026-12-01**
in **43 minutes 34 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,754,733 accepted geometries**, **236,671 graph mismatches**, **8,595 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **32.1204%**. Reports are copied to YSU `control/job-0017`
and summarized in `job-0017-generation_gate.json`.

All eight retained source shards, **5,357,306,771 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0017-source_validation.json`. Verified offload and
standard-reader YSU coordinate checks remain pending. Generation is complete
through job 17: **809,123 structures**, **317,404,150 attempts**, **314,736,503
accepted geometries** and **2,667,647 recorded failures**. The durable full-job YSU
checkpoint remains jobs 0–11; fifteen of job 12's sixteen shards are verified, with
its last copy still advancing. There has been no generation retry or numerical,
index or storage-policy change.

Task **10615_18** started at **11:52:18 UTC** on `b200-8d`, numeric allocation
**11451**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 18–65
are already queued with one eight-GPU allocation at a time. All remaining
**954,806 structures** have 1,000-attempt budgets. Weka still has over 2 TiB free
and source buffers remain ample; no alternate placement was used.

### Job 12 durably verified; slow offload pass completed

At approximately **12:04 UTC**, the last job-12 shard completed verified transfer.
All **sixteen shards**, **8,013,358,447 bytes**, are now on YSU and acknowledged
source copies were reclaimed. `job-0012-coordinate_audit.json` passed checksums,
all **20,000,000** attempt joins, per-ligand identities/summaries and finite
float32 coordinates. Its **646,105,696 coordinate atom rows** reconcile with
cumulative coverage.

Jobs **0–12** passed the cumulative completion audit: **712,778 structures**,
**224,328,150 attempts**, **222,784,285 accepted geometries**, **1,543,865 recorded
failures**, **5,524,383,747 coordinate atom rows**, **144 shards** and
**70,106,571,779 bytes**. Evidence is `job-0012-coordinate_audit.json`,
`jobs-0000-0012-completion_audit.json` and `jobs-0000-0012-production_checkpoint.json`.
This partial durable gate leaves **1,047,882,000 scheduled attempts** beyond it,
including already-generated but not-yet-offloaded jobs 13–17.

The eight-stream pass completed all **25** remaining job-11/job-12 shards:
**9,805,144,099 bytes** in **12,005.270 seconds**, or **0.779 MiB/s logical payload**
including checks and acknowledgments, without a new reset error. This is not a
compressed-wire rate or a pure capacity benchmark. The original report is saved
as `job11-job12-network_degraded_transfer_pass.json`. Offload remains substantially
degraded compared with the earlier successful recovery pass, creating a risk to
final delivery time. The administrator path question remains unanswered; no global
network/memory setting, concurrency cap or safety floor changed.

The next pass is copying jobs 13–17 with all eight streams. Generation is complete
through job 17 (**809,123 structures**, **317,404,150 attempts**), while job 18 is
healthy on the only eight-GPU allocation. Source buffers remain ample and external
filesystem activity has again increased Weka headroom above 2 TiB. No generation
retry or alternate destination was required. Continue monitoring; no duplicate
submission is needed.

### Fifth 1,000-attempt-tier job passed

Task **10615_18** completed with exit code **0:0** at **12:37:51 UTC on 2026-12-01**
in **45 minutes 33 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,745,732 accepted geometries**, **245,364 graph mismatches**, **8,903 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **31.8673%**. Reports are copied to YSU `control/job-0018`
and summarized in `job-0018-generation_gate.json`.

All eight retained source shards, **5,494,834,321 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0018-source_validation.json`. Verified offload and
standard-reader YSU coordinate checks remain pending. Generation is complete
through job 18: **829,123 structures**, **337,404,150 attempts**, **334,482,235
accepted geometries** and **2,921,915 recorded failures**. Generated payloads now
total **101,139,765,103 bytes** in **192 sealed shards**, but only jobs 0–12 are
fully durable/audited on YSU (**70,106,571,779 bytes**, **144 shards**). The later
**48** source-validated shards are protected while copying; do not conflate these
states. The single live pull loop was rechecked, and all eight active copies are
growing without a detected stall.

Task **10615_19** started at **12:38:18 UTC** on `b200-8d`, numeric allocation
**11464**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 19–65
are already queued with one eight-GPU allocation at a time. All remaining
**934,806 structures** have 1,000-attempt budgets. Weka still has over 2 TiB free;
source buffers remain ample. No generation retry, numerical source/index change,
storage-floor adjustment or alternate placement was needed.

### Sixth 1,000-attempt-tier job passed

Task **10615_19** completed with exit code **0:0** at **13:22:59 UTC on 2026-12-01**
in **44 minutes 41 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,824,279 accepted geometries**, **172,826 graph mismatches** and **2,895 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**32.9439%**. Reports are copied to YSU `control/job-0019` and summarized in
`job-0019-generation_gate.json`.

All eight retained source shards, **5,713,737,116 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0019-source_validation.json`. Verified offload and
standard-reader YSU coordinate checks remain pending. Generation is complete
through job 19: **849,123 structures**, **357,404,150 attempts**, **354,306,514
accepted geometries** and **3,097,636 recorded failures**, with **106,853,502,219
bytes** in **200 sealed shards**. The durable full-job checkpoint remains jobs
0–12 (**70,106,571,779 bytes**, **144 shards**); later source payloads remain
protected while copying. No generation retry was required.

Task **10615_20** started at **13:23:18 UTC** on `b200-8d`, numeric allocation
**11477**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 20–65
are already queued with one eight-GPU allocation at a time. All remaining
**914,806 structures** have 1,000-attempt budgets. The native checkout was
rechecked clean at exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677` near 13:25 UTC.
Source buffers remain ample; Weka has approximately 2 TiB free. No numerical,
index or storage-policy change, alternate placement or duplicate submission occurred.

### Final 800-attempt tail durably verified; all lower tiers complete

By approximately **13:39 UTC**, all **eight** job-13 shards had completed verified
offload: **6,191,380,055 bytes**. Their acknowledged source copies were reclaimed.
`job-0013-coordinate_audit.json` passed checksums, all **13,076,000** attempt joins,
per-ligand identities/summaries and finite float32 coordinates. Its **493,739,706
coordinate atom rows** reconcile with cumulative coverage. The smaller tail was
audited against its frozen **16,345-structure** budget, not a full-job assumption.

Jobs **0–13** passed the cumulative completion audit: **729,123 structures**,
**237,404,150 attempts**, **235,710,086 accepted geometries**, **1,694,064 recorded
failures**, **6,018,123,453 coordinate atom rows**, **152 shards** and
**76,297,951,834 bytes**. Evidence is `job-0013-coordinate_audit.json`,
`jobs-0000-0013-completion_audit.json` and `jobs-0000-0013-production_checkpoint.json`.
This completes verified destination coverage of all 10/100/800-attempt cohorts.
The remaining **1,034,806,000 attempts beyond this partial durable gate** are the
1,000-attempt cohort, including already-generated source jobs 14–19.

Generation is complete through job 19 (**849,123 structures**, **357,404,150
attempts**), while job 20 is healthy on the only eight-GPU allocation. All eight
offload streams are now copying job-14 shards; source buffers remain ample. Weka
free space has declined to approximately **1.9 TiB**, still above the planning
reserve and unchanged safety floor. No numerical/index/storage-policy change,
generation retry, alternate placement or duplicate submission was required.

### Seventh 1,000-attempt-tier job passed; job 14 durable

Task **10615_20** completed with exit code **0:0** at **14:10:33 UTC on 2026-12-01**
in **47 minutes 15 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,815,312 accepted geometries**, **176,648 graph mismatches**, **8,039 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **30.9511%**. Reports are copied to YSU `control/job-0020`
and summarized in `job-0020-generation_gate.json`.

All eight retained source shards, **5,792,263,442 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0020-source_validation.json`. Verified offload and
standard-reader destination coordinate checks remain pending. Generation is
complete through job 20: **869,123 structures**, **377,404,150 attempts**,
**374,121,826 accepted geometries**, **3,282,324 recorded failures**,
**112,645,765,661 bytes** and **208 sealed shards**.

Meanwhile, all eight job-14 shards (**4,054,723,525 bytes**) completed verified
offload and acknowledged source reclamation. `job-0014-coordinate_audit.json`
passed checksums, all **20,000,000** attempt joins and finite float32 coordinates;
its **318,462,675 coordinate atom rows** reconcile with cumulative coverage.
Jobs **0–14** passed the cumulative completion audit: **749,123 structures**,
**257,404,150 attempts**, **255,442,982 accepted geometries**, **1,961,168 recorded
failures**, **6,336,586,128 coordinate atom rows**, **160 shards** and
**80,352,675,359 bytes**. Evidence is the job-14 coordinate audit,
`jobs-0000-0014-completion_audit.json` and `jobs-0000-0014-production_checkpoint.json`.
This partial durable gate leaves **1,014,806,000 scheduled attempts** beyond it,
including already-generated source jobs 15–20.

Copy growth across the same eight partial shards averaged approximately **3.76
MiB/s** in the 14:00–14:04 interval, above the preceding degraded pass's rate.
This short logical-file-growth observation is not a sustained wire-capacity
benchmark or proof of root-cause resolution. No tuning changed. External
filesystem activity also restored Weka headroom above 2 TiB again; all guards
remain enabled. The native source and scientific policy remain frozen.

Task **10615_21** started at **14:10:48 UTC** on `b200-8d`, numeric allocation
**11491**, with the same **20,000-structure/20,000,000-attempt** budget. Jobs 21–65
are already queued with one eight-GPU allocation at a time. All remaining
**894,806 structures** have 1,000-attempt budgets. Source buffers remain ample;
no generation retry, alternate placement or duplicate submission was required.

### Job 15 durably verified; copy progress remains improved but variable

By approximately **14:35 UTC**, all eight job-15 shards had completed verified
offload: **4,808,811,295 bytes**. Their acknowledged source copies were reclaimed.
`job-0015-coordinate_audit.json` passed checksums, all **20,000,000** attempt joins,
per-ligand identities/summaries and finite float32 coordinates. Its **380,618,740
coordinate atom rows** reconcile with cumulative coverage.

Jobs **0–15** passed the cumulative completion audit: **769,123 structures**,
**277,404,150 attempts**, **275,214,546 accepted geometries**, **2,189,604 recorded
failures**, **6,717,204,868 coordinate atom rows**, **168 shards** and
**85,161,486,654 bytes**. Evidence is `job-0015-coordinate_audit.json`,
`jobs-0000-0015-completion_audit.json` and `jobs-0000-0015-production_checkpoint.json`.
This partial durable gate leaves **994,806,000 scheduled attempts** beyond it,
including already-generated source jobs 16–20.

Recent same-shard copy-growth intervals ranged approximately **2.7–3.8 MiB/s**,
above the preceding degraded pass. Rates are variable, include logical file growth
rather than wire traffic, and are not proof of root-cause resolution. No global or
per-client tuning changed. All eight streams are now copying job-16 shards, and
source buffers remain ample. Weka has over 2 TiB free again; all guards remain.

Generation remains complete through job 20 (**869,123 structures**, **377,404,150
attempts**), while job 21 is healthy on the only eight-GPU allocation. All remaining
jobs are already queued. No numerical/index/storage-policy change, generation
retry, alternate placement or duplicate submission was required.

### Eighth 1,000-attempt-tier job passed; job 16 durable

Task **10615_21** completed with exit code **0:0** at **14:57:15 UTC on 2026-12-01**
in **46 minutes 27 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,818,635 accepted geometries**, **177,797 graph mismatches**, **3,567 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **31.9753%**. Reports are copied to YSU `control/job-0021`
and summarized in `job-0021-generation_gate.json`.

All eight retained source shards, **5,950,972,213 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0021-source_validation.json`. Verified offload and
standard-reader destination coordinate checks remain pending. Generation is
complete through job 21: **889,123 structures**, **397,404,150 attempts**,
**393,940,461 accepted geometries**, **3,463,689 recorded failures**,
**118,596,737,874 bytes** and **216 sealed shards**. More than half the input
structures have been generated, but the remaining **874,806 structures** all
have 1,000-attempt budgets; this is not a halfway-compute claim.

By approximately **15:07 UTC**, all eight job-16 shards (**5,126,137,357 bytes**)
had completed verified offload and acknowledged source reclamation. Its
standard-reader audit passed all **20,000,000** attempt joins and finite float32
coordinates, with **406,428,194 coordinate atom rows** reconciling with cumulative
coverage. Jobs **0–16** passed the cumulative completion audit: **789,123
structures**, **297,404,150 attempts**, **294,981,770 accepted geometries**,
**2,422,380 recorded failures**, **7,123,633,062 coordinate atom rows**, **176 shards**
and **90,287,624,011 bytes**. Evidence is `job-0016-coordinate_audit.json`,
`jobs-0000-0016-completion_audit.json` and `jobs-0000-0016-production_checkpoint.json`.
This partial durable gate leaves **974,806,000 scheduled attempts** beyond it,
including already-generated source jobs 17–21.

Task **10615_22** started at **14:57:18 UTC** on `b200-8d`, numeric allocation
**11519**, with the same **20,000-structure/20,000,000-attempt** budget. All remaining
jobs are already queued with one eight-GPU allocation at a time. Offload continues
with job-17 shards; source buffers remain ample and Weka has over 2 TiB free.
No numerical/index/storage-policy change, generation retry, alternate placement
or duplicate submission was required.

### Ninth 1,000-attempt-tier job passed; job 17 durable

Task **10615_22** completed with exit code **0:0** at **15:46:09 UTC on 2026-12-01**
in **48 minutes 51 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,784,391 accepted geometries**, **204,192 graph mismatches** and **11,417 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**30.3523%**. Reports are copied to YSU `control/job-0022` and summarized in
`job-0022-generation_gate.json`.

All eight retained source shards, **5,999,362,333 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0022-source_validation.json`. Verified offload and
standard-reader destination coordinate checks remain pending. Generation is
complete through job 22: **909,123 structures**, **417,404,150 attempts**,
**413,724,852 accepted geometries**, **3,679,298 recorded failures**,
**124,596,100,207 bytes** and **224 sealed shards**. The remaining **854,806
structures** all have 1,000-attempt budgets.

By approximately **15:39 UTC**, all eight job-17 shards (**5,357,306,771 bytes**)
had completed verified offload and acknowledged source reclamation. Its standard
reader audit passed all **20,000,000** attempt joins and finite float32 coordinates,
with **424,716,407 coordinate atom rows** reconciling with cumulative coverage.
Jobs **0–17** passed the cumulative completion audit: **809,123 structures**,
**317,404,150 attempts**, **314,736,503 accepted geometries**, **2,667,647 recorded
failures**, **7,548,349,469 coordinate atom rows**, **184 shards** and
**95,644,930,782 bytes**. Evidence is `job-0017-coordinate_audit.json`,
`jobs-0000-0017-completion_audit.json` and `jobs-0000-0017-production_checkpoint.json`.
This partial durable gate leaves **954,806,000 scheduled attempts** beyond it,
including already-generated source jobs 18–22.

The completed jobs 13–17 offload pass verified all **40 shards**, **25,538,359,003
bytes**, in **12,782.454 seconds**, approximately **1.91 MiB/s logical payload**
including verification/acknowledgments. This pass spans both slower and improved
intervals and is not a pure wire-capacity benchmark. No transfer setting changed.
Its original report is saved as `jobs13-17-offload-pass.json`; the next eight-stream
pass is copying later completed jobs. Source buffers remain ample and Weka has
over 2 TiB free; all guards remain enabled.

Task **10615_23** started at **15:46:18 UTC** on `b200-8d`, numeric allocation
**11531**, with the same **20,000-structure/20,000,000-attempt** budget. All remaining
jobs are already queued with one eight-GPU allocation at a time. No numerical,
index or storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Job 18 durably verified; over 100 GB of sealed payloads on YSU

By approximately **16:15 UTC**, all eight job-18 shards had completed verified
offload and acknowledged source reclamation: **5,494,834,321 bytes**. Destination
receipts preceded completion of the source acknowledgment step briefly; no source
copy was removed manually or before verification. `job-0018-coordinate_audit.json`
passed checksums, all **20,000,000** attempt joins, per-ligand identities/summaries
and finite float32 coordinates. Its **435,667,315 coordinate atom rows** reconcile
with cumulative coverage.

Jobs **0–18** passed the cumulative completion audit: **829,123 structures**,
**337,404,150 attempts**, **334,482,235 accepted geometries**, **2,921,915 recorded
failures**, **7,984,016,784 coordinate atom rows**, **192 shards** and
**101,139,765,103 bytes**. Evidence is `job-0018-coordinate_audit.json`,
`jobs-0000-0018-completion_audit.json` and `jobs-0000-0018-production_checkpoint.json`.
This partial durable gate leaves **934,806,000 scheduled attempts** beyond it,
including already-generated source jobs 19–22.

Generation is complete through job 22 (**909,123 structures**, **417,404,150
attempts**), while job 23 is healthy on the only eight-GPU allocation. The live
eight-stream loop continues copying later completed jobs, with all safety floors
unchanged. Source buffers remain ample; Weka has over 2 TiB free. No numerical,
index or storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Tenth 1,000-attempt-tier job passed

Task **10615_23** completed with exit code **0:0** at **16:33:58 UTC on 2026-12-01**
in **47 minutes 40 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,827,700 accepted geometries**, **169,295 graph mismatches** and **3,005 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**32.2949%**. Reports are copied to YSU `control/job-0023` and summarized in
`job-0023-generation_gate.json`.

All eight retained source shards, **6,196,882,647 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0023-source_validation.json`. Verified offload and
standard-reader destination coordinate checks remain pending. Generation is
complete through job 23: **929,123 structures**, **437,404,150 attempts**,
**433,552,552 accepted geometries**, **3,851,598 recorded failures**,
**130,792,982,854 bytes** and **232 sealed shards**. The remaining **834,806
structures** all have 1,000-attempt budgets. The durable checkpoint remains jobs
0–18 (**101,139,765,103 bytes**, **192 shards**), with later payloads protected.

Task **10615_24** started at **16:34:19 UTC** on `b200-8d`, numeric allocation
**11542**, with the same **20,000-structure/20,000,000-attempt** budget. All remaining
jobs are already queued with one eight-GPU allocation at a time. The native
checkout was rechecked clean at exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`.
Source buffers remain ample and Weka has over 2 TiB free. No numerical, index or
storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Job 19 durably verified

By approximately **16:49 UTC**, all eight job-19 shards had completed verified
offload and acknowledged source reclamation: **5,713,737,116 bytes**.
`job-0019-coordinate_audit.json` passed checksums, all **20,000,000** attempt joins,
per-ligand identities/summaries and finite float32 coordinates. Its **455,958,417
coordinate atom rows** reconcile with cumulative coverage.

Jobs **0–19** passed the cumulative completion audit: **849,123 structures**,
**357,404,150 attempts**, **354,306,514 accepted geometries**, **3,097,636 recorded
failures**, **8,439,975,201 coordinate atom rows**, **200 shards** and
**106,853,502,219 bytes**. Evidence is `job-0019-coordinate_audit.json`,
`jobs-0000-0019-completion_audit.json` and `jobs-0000-0019-production_checkpoint.json`.
This partial durable gate leaves **914,806,000 scheduled attempts** beyond it,
including already-generated source jobs 20–23.

Generation remains complete through job 23 (**929,123 structures**, **437,404,150
attempts**), while job 24 is healthy on the only eight-GPU allocation. The live
eight-stream loop continues copying later completed jobs with all guards enabled.
Source buffers remain ample; Weka has over 2 TiB free. No numerical, index or
storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Eleventh 1,000-attempt-tier job passed; job 20 durable

Task **10615_24** completed with exit code **0:0** at **17:24:22 UTC on 2026-12-01**
in **50 minutes 3 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,773,506 accepted geometries**, **220,285 graph mismatches**, **6,208 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **30.3076%**. Reports are copied to YSU `control/job-0024`
and summarized in `job-0024-generation_gate.json`.

All eight retained source shards, **6,206,545,574 bytes**, independently passed
native checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with
the reports; evidence is `job-0024-source_validation.json`. Verified offload and
standard-reader destination coordinate checks remain pending. Generation is
complete through job 24: **949,123 structures**, **457,404,150 attempts**,
**453,326,058 accepted geometries**, **4,078,092 recorded failures**,
**136,999,528,428 bytes** and **240 sealed shards**. The remaining **814,806
structures** all have 1,000-attempt budgets.

By approximately **17:15 UTC**, all eight job-20 shards (**5,792,263,442 bytes**)
had completed verified offload and acknowledged source reclamation. Its standard
reader audit passed all **20,000,000** attempt joins and finite float32 coordinates,
with **462,035,934 coordinate atom rows** reconciling with cumulative coverage.
Jobs **0–20** passed the cumulative completion audit: **869,123 structures**,
**377,404,150 attempts**, **374,121,826 accepted geometries**, **3,282,324 recorded
failures**, **8,902,011,135 coordinate atom rows**, **208 shards** and
**112,645,765,661 bytes**. Evidence is `job-0020-coordinate_audit.json`,
`jobs-0000-0020-completion_audit.json` and `jobs-0000-0020-production_checkpoint.json`.
This partial durable gate leaves **894,806,000 scheduled attempts** beyond it,
including already-generated source jobs 21–24.

Task **10615_25** started at **17:24:49 UTC** on `b200-8d`, numeric allocation
**11555**, with the same **20,000-structure/20,000,000-attempt** budget. All remaining
jobs are already queued with one eight-GPU allocation at a time. Offload continues
with job-21 shards, source buffers remain ample, and Weka still has over 2 TiB
free. No numerical, index or storage-policy change, generation retry, alternate
placement or duplicate submission was required.

### Job 21 durably verified

By approximately **17:53 UTC**, all eight job-21 shards had completed verified
offload and acknowledged source reclamation: **5,950,972,213 bytes**. Its standard
reader audit passed payload checksums, all **20,000,000** attempt joins and finite
float32 coordinates. The **475,647,240 coordinate atom rows** reconcile with
cumulative coverage.

Jobs **0–21** passed the cumulative completion audit: **889,123 structures**,
**397,404,150 attempts**, **393,940,461 accepted geometries**, **3,463,689 recorded
failures**, **9,377,658,375 coordinate atom rows**, **216 shards** and
**118,596,737,874 bytes**. Evidence is `job-0021-coordinate_audit.json`,
`jobs-0000-0021-completion_audit.json` and `jobs-0000-0021-production_checkpoint.json`.
This partial durable gate leaves **874,806,000 scheduled attempts** beyond it,
including already-generated source jobs 22–24.

The next eight-stream offload pass has started copying jobs 22–24. Job 25 remains
healthy on the only eight-GPU allocation, source buffers remain ample, and Weka
has over 2 TiB free. No numerical, index or storage-policy change, generation
retry, alternate placement or duplicate submission was required.

### Twelfth 1,000-attempt-tier job passed

Task **10615_25** completed with exit code **0:0** at **18:14:39 UTC on 2026-12-01**
in **49 minutes 50 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,858,073 accepted geometries**, **134,559 graph mismatches** and **7,368 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**28.5732%**. Reports are copied to YSU `control/job-0025`; evidence is
`job-0025-generation_gate.json`.

Its **16 sealed shards**, **6,379,399,660 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. The size-based writer split
each rank into two shards; all attempts and complete per-ligand budgets reconcile.
Eight worker reports are not assumed to mean eight shards. Evidence is
`job-0025-source_validation.json`; destination coordinate checks remain pending.

Generation is complete through job 25: **969,123 structures**, **477,404,150
attempts**, **473,184,131 accepted geometries**, **4,220,019 recorded failures**,
**256 shards** and **143,378,928,088 bytes**. Jobs **0–21 remain fully durable**;
source jobs 22–25 await completion of verified offload and standard-reader audits.

Task **10615_26** started at **18:14:49 UTC**, numeric allocation **11564**, on
`b200-8d` with the same **20,000-structure/20,000,000-attempt** budget. The only
eight-stream pull loop continues copying jobs 22–24. Source buffers remain ample
and Weka has about 2 TiB free. No numerical, index or storage-policy change,
generation retry, alternate placement or duplicate submission was required.

### Job 22 durably verified

By approximately **18:40 UTC**, all eight job-22 shards had completed verified
offload and acknowledged source reclamation: **5,999,362,333 bytes**. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **478,251,409 coordinate atom rows** reconcile with cumulative
coverage.

Jobs **0–22** passed the cumulative completion audit: **909,123 structures**,
**417,404,150 attempts**, **413,724,852 accepted geometries**, **3,679,298 recorded
failures**, **9,855,909,784 coordinate atom rows**, **224 shards** and
**124,596,100,207 bytes**. Evidence is `job-0022-coordinate_audit.json`,
`jobs-0000-0022-completion_audit.json` and `jobs-0000-0022-production_checkpoint.json`.
This partial durable gate leaves **854,806,000 scheduled attempts** beyond it,
including already-generated source jobs 23–25.

Job 26 remains healthy on the only eight-GPU allocation. The existing eight-stream
pull loop is copying job 23, with source buffers ample and approximately 1.88 TiB
free on Weka. No numerical, index or storage-policy change, generation retry,
alternate placement or duplicate submission was required.

### Thirteenth 1,000-attempt-tier job passed; job 23 durable

Task **10615_26** completed with exit code **0:0** at **19:05:00 UTC on 2026-12-01**
in **50 minutes 11 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,807,083 accepted geometries**, **188,504 graph mismatches** and **4,413 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**31.5892%**. Reports are copied to YSU `control/job-0026`; evidence is
`job-0026-generation_gate.json`.

Its **16 sealed shards**, **6,447,468,545 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage; counts reconcile with every
worker report. Evidence is `job-0026-source_validation.json`. Verified offload and
standard-reader destination coordinate checks remain pending. Generation is
complete through job 26: **989,123 structures**, **497,404,150 attempts**,
**492,991,214 accepted geometries**, **4,412,936 recorded failures**, **272 shards**
and **149,826,396,633 bytes**. The remaining **774,806 structures** all have
1,000-attempt budgets.

By approximately **19:08 UTC**, all eight job-23 shards (**6,196,882,647 bytes**)
had completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates, with **495,692,500 coordinate atom rows** reconciling with cumulative
coverage. Jobs **0–23** passed the cumulative completion audit: **929,123
structures**, **437,404,150 attempts**, **433,552,552 accepted geometries**,
**3,851,598 recorded failures**, **10,351,602,284 coordinate atom rows**, **232
shards** and **130,792,982,854 bytes**. Evidence is `job-0023-coordinate_audit.json`,
`jobs-0000-0023-completion_audit.json` and `jobs-0000-0023-production_checkpoint.json`.
This partial durable gate leaves **834,806,000 scheduled attempts** beyond it,
including already-generated source jobs 24–26.

Task **10615_27** started at **19:05:19 UTC** on `b200-8d`, numeric allocation
**11574**, with the same **20,000-structure/20,000,000-attempt** budget. The next
generation is healthy and the eight-stream loop is copying job 24. Weka has about
1.66 TiB free, with source buffers ample and every disk guard enabled. The native
checkout was rechecked clean at exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`.
No numerical, index or storage-policy change, generation retry, alternate
placement or duplicate submission was required.

### Job 24 durably verified

By approximately **19:32 UTC**, job 24's eight shards (**6,206,545,574 bytes**) had
completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **494,337,650 coordinate atom rows** reconcile with cumulative
coverage.

Jobs **0–24** passed the cumulative completion audit: **949,123 structures**,
**457,404,150 attempts**, **453,326,058 accepted geometries**, **4,078,092 recorded
failures**, **10,845,939,934 coordinate atom rows**, **240 shards** and
**136,999,528,428 bytes**. Evidence is `job-0024-coordinate_audit.json`,
`jobs-0000-0024-completion_audit.json` and `jobs-0000-0024-production_checkpoint.json`.
This partial durable gate leaves **814,806,000 scheduled attempts** beyond it,
including already-generated source jobs 25–26.

The completed jobs-22–24 transfer pass verified **24 shards**, **18,402,790,554
bytes**, in **5,705.874 seconds**, approximately **3.076 MiB/s** of logical payload
including copy, verification and acknowledgement. Evidence is
`jobs22-24-offload-pass.json`. The same guarded eight-stream loop has begun its
next pass and already verified seven small job-25 shards. No concurrency or
network setting was changed to obtain the observed improvement.

Job 27 remains healthy on the only eight-GPU allocation, with source buffers
ample and approximately 1.37 TiB free on Weka. No numerical, index or storage-policy
change, generation retry, alternate placement or duplicate submission was required.

### Job 25 durably verified

By approximately **19:56 UTC**, job 25's **16 shards**, **6,379,399,660 bytes**, had
completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **511,211,349 coordinate atom rows** reconcile with cumulative
coverage.

Jobs **0–25** passed the cumulative completion audit: **969,123 structures**,
**477,404,150 attempts**, **473,184,131 accepted geometries**, **4,220,019 recorded
failures**, **11,357,151,283 coordinate atom rows**, **256 shards** and
**143,378,928,088 bytes**. Evidence is `job-0025-coordinate_audit.json`,
`jobs-0000-0025-completion_audit.json` and `jobs-0000-0025-production_checkpoint.json`.
This partial durable gate leaves **794,806,000 scheduled attempts** beyond it,
including already-generated source job 26.

The existing eight-stream loop is copying job 26. Job 27 is nearing completion on
the only eight-GPU allocation, with all ranks healthy and approximately 1.30 TiB
free on Weka. No numerical, index or storage-policy change, generation retry,
alternate placement or duplicate submission was required.

### Fourteenth 1,000-attempt-tier job passed; one million structures exceeded

Task **10615_27** completed with exit code **0:0** at **19:58:13 UTC on 2026-12-01**
in **52 minutes 54 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,791,832 accepted geometries**, **199,361 graph mismatches**, **8,805 parse
errors** and **two no-span outputs**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **28.7260%**. Reports are copied to YSU `control/job-0027`;
evidence is `job-0027-generation_gate.json`.

Its **16 sealed shards**, **6,469,967,750 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0027-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 27: **1,009,123 structures**, **517,404,150
attempts**, **512,783,046 accepted geometries**, **4,621,104 recorded failures**,
**288 shards** and **156,296,364,383 bytes**. The remaining **754,806 structures**
all have 1,000-attempt budgets. Jobs **0–25 remain fully durable**; source jobs
26–27 await verified offload and destination audits.

Task **10615_28** started at **19:58:19 UTC** on `b200-8d`, numeric allocation
**11583**, with the same **20,000-structure/20,000,000-attempt** budget. The only
eight-stream pull loop continues copying job 26, source buffers remain ample,
and Weka has about 1.29 TiB free. No numerical, index or storage-policy change,
generation retry, alternate placement or duplicate submission was required.

### Job 26 durably verified

By approximately **20:21 UTC**, job 26's **16 shards**, **6,447,468,545 bytes**, had
completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **514,984,158 coordinate atom rows** reconcile with cumulative
coverage.

Jobs **0–26** passed the cumulative completion audit: **989,123 structures**,
**497,404,150 attempts**, **492,991,214 accepted geometries**, **4,412,936 recorded
failures**, **11,872,135,441 coordinate atom rows**, **272 shards** and
**149,826,396,633 bytes**. Evidence is `job-0026-coordinate_audit.json`,
`jobs-0000-0026-completion_audit.json` and `jobs-0000-0026-production_checkpoint.json`.
This partial durable gate leaves **774,806,000 scheduled attempts** beyond it,
including already-generated source job 27.

The completed jobs-25–26 transfer pass verified **32 new shards**, **12,826,868,205
bytes**, in **2,953.563 seconds**, approximately **4.142 MiB/s** of logical payload
including copy, verification and acknowledgement. Four already-verified shards
were recognized idempotently; no data was regenerated. Evidence is
`jobs25-26-offload-pass.json`. The same guarded eight-stream loop will next copy
job 27; its normal between-pass pause is not treated as a transfer failure.

Job 28 remains healthy on the only eight-GPU allocation, source buffers are ample,
and Weka has approximately 1.24 TiB free. No numerical, index or storage-policy
change, generation retry, alternate placement or duplicate submission was required.

### Job 27 durable; offload caught up with completed generation

By approximately **20:45 UTC**, job 27's **16 shards**, **6,469,967,750 bytes**, had
completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **516,045,598 coordinate atom rows** reconcile with cumulative
coverage.

Jobs **0–27** passed the cumulative completion audit: **1,009,123 structures**,
**517,404,150 attempts**, **512,783,046 accepted geometries**, **4,621,104 recorded
failures**, **12,388,181,039 coordinate atom rows**, **288 shards** and
**156,296,364,383 bytes**. Evidence is `job-0027-coordinate_audit.json`,
`jobs-0000-0027-completion_audit.json` and `jobs-0000-0027-production_checkpoint.json`.
This partial durable gate leaves **754,806,000 scheduled attempts** beyond it.

At **20:44 UTC**, the retained sealed-source backlog reached **zero**: offload had
caught up with all completed generation. The same guarded eight-stream loop
continued polling, without a restart or any network/concurrency change. Its normal
idle passes were not treated as failures. This is an observed recovery of campaign
throughput, not an established diagnosis or resolution of the earlier network loss.

Job 28 is nearing completion on the only eight-GPU allocation; its first source
shard has now sealed and can be copied as the job continues. All eight ranks are
healthy, source buffers are ample, and Weka has approximately 1.18 TiB free. No
numerical, index or storage-policy change, generation retry, alternate placement
or duplicate submission was required.

### Fifteenth 1,000-attempt-tier job passed

Task **10615_28** completed with exit code **0:0** at **20:48:34 UTC on 2026-12-01**
in **50 minutes 15 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,877,368 accepted geometries**, **119,329 graph mismatches**, **3,302 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **32.0353%**. Reports are copied to YSU `control/job-0028`;
evidence is `job-0028-generation_gate.json`.

Its **16 sealed shards**, **6,684,103,105 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0028-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 28: **1,029,123 structures**, **537,404,150
attempts**, **532,660,414 accepted geometries**, **4,743,736 recorded failures**,
**304 shards** and **162,980,467,488 bytes**. The remaining **734,806 structures**
all have 1,000-attempt budgets. Jobs **0–27 remain fully durable**; only completed
source job 28 awaits verified offload and destination audits.

Task **10615_29** started at **20:49:03 UTC** on `b200-8d`, numeric allocation
**11585**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
pull loop first discovered one early job-28 shard, which is copying without a
stall; later sealed files will enter its next inventory pass. The eight-stream
limit is a cap, not a guarantee that eight eligible files are present in every
snapshot. Source buffers remain ample, with approximately 1.17 TiB free on Weka.
No numerical, index or storage-policy change, generation retry, alternate
placement or duplicate submission was required.

### Job 28 durable; offload caught up again

By approximately **21:26 UTC**, job 28's **16 shards**, **6,684,103,105 bytes**, had
completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **536,688,936 coordinate atom rows** reconcile with cumulative
coverage.

Jobs **0–28** passed the cumulative completion audit: **1,029,123 structures**,
**537,404,150 attempts**, **532,660,414 accepted geometries**, **4,743,736 recorded
failures**, **12,924,869,975 coordinate atom rows**, **304 shards** and
**162,980,467,488 bytes**. Evidence is `job-0028-coordinate_audit.json`,
`jobs-0000-0028-completion_audit.json` and `jobs-0000-0028-production_checkpoint.json`.
This partial durable gate leaves **734,806,000 scheduled attempts** beyond it.

The existing eight-stream loop copied the early singleton shard, then discovered
and copied the remaining sealed job-28 files in its next pass. By **21:25 UTC**,
the retained sealed-source backlog was again **zero**, with no transfer restart,
network/concurrency change or duplicate copy process needed. Partial copies and
unverified source data were never reclaimed.

Job 29 remains healthy on the only eight-GPU allocation, source buffers are ample,
and Weka has approximately 1.10 TiB free. No numerical, index or storage-policy
change, generation retry, alternate placement or duplicate submission was required.

### Sixteenth 1,000-attempt-tier job passed

Task **10615_29** completed with exit code **0:0** at **21:41:34 UTC on 2026-12-01**
in **52 minutes 31 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,804,936 accepted geometries**, **189,492 graph mismatches**, **5,571 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **30.4483%**. Reports are copied to YSU `control/job-0029`;
evidence is `job-0029-generation_gate.json`.

Its **16 sealed shards**, **6,694,484,868 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0029-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 29: **1,049,123 structures**, **557,404,150
attempts**, **552,465,350 accepted geometries**, **4,938,800 recorded failures**,
**320 shards** and **169,674,952,356 bytes**. The remaining **714,806 structures**
all have 1,000-attempt budgets. Jobs **0–28 remain fully durable**; only completed
source job 29 awaits verified offload and destination audits.

Task **10615_30** started at **21:41:51 UTC** on `b200-8d`, numeric allocation
**11594**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
eight-stream loop is copying job 29, with source buffers ample and approximately
1.07 TiB free on Weka. The native checkout was rechecked clean at exactly
`64c7a1e4bb0bc4071349e239d8ed4aa0559e1677` at approximately **21:26 UTC**. No
numerical, index or storage-policy change, generation retry, alternate placement
or duplicate submission was required.

### Job 29 durably verified

By approximately **22:19 UTC**, job 29's **16 shards**, **6,694,484,868 bytes**, had
completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **534,733,272 coordinate atom rows** reconcile with cumulative
coverage. The CPU audit completed normally without a retry.

Jobs **0–29** passed the cumulative completion audit: **1,049,123 structures**,
**557,404,150 attempts**, **552,465,350 accepted geometries**, **4,938,800 recorded
failures**, **13,459,603,247 coordinate atom rows**, **320 shards** and
**169,674,952,356 bytes**. Evidence is `job-0029-coordinate_audit.json`,
`jobs-0000-0029-completion_audit.json` and `jobs-0000-0029-production_checkpoint.json`.
This partial durable gate leaves **714,806,000 scheduled attempts** beyond it.

The retained sealed-source backlog reached **zero** by **22:13 UTC**. The existing
eight-stream loop remains running and will discover job-30 shards as they seal;
it was not restarted. Job 30 remains healthy on the only eight-GPU allocation,
with source buffers ample and approximately 1.02 TiB free on Weka. No numerical,
index or storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Seventeenth 1,000-attempt-tier job passed

Task **10615_30** completed with exit code **0:0** at **22:35:49 UTC on 2026-12-01**
in **53 minutes 58 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,830,866 accepted geometries**, **161,283 graph mismatches**, **7,850 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **28.0202%**. Reports are copied to YSU `control/job-0030`;
evidence is `job-0030-generation_gate.json`.

Its **16 sealed shards**, **6,777,018,677 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0030-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 30: **1,069,123 structures**, **577,404,150
attempts**, **572,296,216 accepted geometries**, **5,107,934 recorded failures**,
**336 shards** and **176,451,971,033 bytes**. The remaining **694,806 structures**
all have 1,000-attempt budgets. Jobs **0–29 remain fully durable**; only completed
source job 30 awaits verified offload and destination audits.

Task **10615_31** started at **22:35:59 UTC** on `b200-8d`, numeric allocation
**11638**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
pull loop discovered two early job-30 shards and is copying them without a stall;
the remaining sealed files will be discovered in its next inventory pass. Source
buffers remain ample, with approximately 0.97 TiB free on Weka. No numerical,
index or storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Eighteenth 1,000-attempt-tier job passed; job 30 durable

Task **10615_31** completed with exit code **0:0** at **23:28:24 UTC on 2026-12-01**
in **52 minutes 25 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,864,358 accepted geometries**, **131,627 graph mismatches** and **4,015 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**31.2020%**. Reports are copied to YSU `control/job-0031`; evidence is
`job-0031-generation_gate.json`.

Its **16 sealed shards**, **6,924,478,086 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0031-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending. Generation is
complete through job 31: **1,089,123 structures**, **597,404,150 attempts**,
**592,160,574 accepted geometries**, **5,243,576 recorded failures**, **352 shards**
and **183,376,449,119 bytes**. The remaining **674,806 structures** all have
1,000-attempt budgets.

By approximately **23:31 UTC**, all **16 job-30 shards**, **6,777,018,677 bytes**,
had completed verified offload and acknowledged source reclamation. Its standard
reader audit passed checksums, all **20,000,000** attempt joins and finite float32
coordinates. Its **542,343,168 coordinate atom rows** reconcile with cumulative
coverage. Jobs **0–30** passed the cumulative completion audit: **1,069,123
structures**, **577,404,150 attempts**, **572,296,216 accepted geometries**,
**5,107,934 recorded failures**, **14,001,946,415 coordinate atom rows**, **336
shards** and **176,451,971,033 bytes**. Evidence is `job-0030-coordinate_audit.json`,
`jobs-0000-0030-completion_audit.json` and `jobs-0000-0030-production_checkpoint.json`.
This partial durable gate leaves **694,806,000 scheduled attempts** beyond it,
including already-generated source job 31.

Task **10615_32** started at **23:28:51 UTC** on `b200-8d`, numeric allocation
**11642**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
eight-stream loop remains running and will copy the next sealed output. Source
buffers remain ample; Weka has approximately 0.88 TiB free, fluctuating with shared
filesystem activity. Every disk guard remains enabled. No numerical, index or
storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Job 31 durably verified

By approximately **00:21 UTC on 2026-12-02**, job 31's **16 shards**,
**6,924,478,086 bytes**, had completed verified offload and acknowledged source
reclamation. Its standard reader audit passed checksums, all **20,000,000** attempt
joins and finite float32 coordinates. Its **556,202,024 coordinate atom rows**
reconcile with cumulative coverage.

Jobs **0–31** passed the cumulative completion audit: **1,089,123 structures**,
**597,404,150 attempts**, **592,160,574 accepted geometries**, **5,243,576 recorded
failures**, **14,558,148,439 coordinate atom rows**, **352 shards** and
**183,376,449,119 bytes**. Evidence is `job-0031-coordinate_audit.json`,
`jobs-0000-0031-completion_audit.json` and `jobs-0000-0031-production_checkpoint.json`.
This partial durable gate leaves **674,806,000 scheduled attempts** beyond it.

The existing eight-stream loop has completed offload of job 31 and can discover
the first sealed job-32 shards. Job 32 remains healthy on the only eight-GPU
allocation; its first eight shards are sealed while generation continues. Source
buffers remain ample, with approximately 0.78 TiB free on Weka. No numerical,
index or storage-policy change, generation retry, alternate placement or duplicate
submission was required.

### Nineteenth 1,000-attempt-tier job passed; 33 of 66 generation chunks complete

Task **10615_32** completed with exit code **0:0** at **00:23:35 UTC on 2026-12-02**
in **54 minutes 44 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,825,486 accepted geometries**, **168,155 graph mismatches**, **6,358 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **29.9269%**. Reports are copied to YSU `control/job-0032`;
evidence is `job-0032-generation_gate.json`.

Its **16 sealed shards**, **6,932,501,597 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0032-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 32: **1,109,123 structures**, **617,404,150
attempts**, **611,986,060 accepted geometries**, **5,418,090 recorded failures**,
**368 shards** and **190,308,950,716 bytes**. These are **33 of 66 chunks**, not yet
half of all scheduled attempts. The remaining **654,806 structures** all have
1,000-attempt budgets. Jobs **0–31 remain fully durable**; only completed source
job 32 awaits verified offload and destination audits.

Task **10615_33** started at **00:23:58 UTC** on `b200-8d`, numeric allocation
**11648**, with the same **20,000-structure/20,000,000-attempt** budget. The native
checkout was rechecked clean at exactly `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`
at approximately **00:26 UTC**. The only eight-stream loop is copying job 32,
source buffers are ample, and Weka has approximately 0.77 TiB free. Every disk
guard remains enabled. No numerical, index or storage-policy change, generation
retry, alternate placement or duplicate submission was required.

### Job 32 durably verified; storage authority remains unchanged

By approximately **01:08 UTC on 2026-12-02**, job 32's **16 shards**,
**6,932,501,597 bytes**, had completed verified offload and acknowledged source
reclamation. Its standard reader audit passed checksums, all **20,000,000** attempt
joins and finite float32 coordinates. Its **555,113,608 coordinate atom rows**
reconcile with cumulative coverage.

Jobs **0–32** passed the cumulative completion audit: **1,109,123 structures**,
**617,404,150 attempts**, **611,986,060 accepted geometries**, **5,418,090 recorded
failures**, **15,113,262,047 coordinate atom rows**, **368 shards** and
**190,308,950,716 bytes**. Evidence is `job-0032-coordinate_audit.json`,
`jobs-0000-0032-completion_audit.json` and `jobs-0000-0032-production_checkpoint.json`.
This partial durable gate leaves **654,806,000 scheduled attempts** beyond it.
The retained sealed-source backlog reached **zero** by **01:05 UTC**.

At approximately **01:00 UTC**, fresh read-only capacity checks found
**783,994,650,624 bytes** free on shared Weka and **348,803,563,520 bytes** free
under owner-writable `/data/mbedrosian` on separate NFS `172.26.30.200:/data`.
Because primary headroom is falling, the user was asked to arrange reserved/free
Weka space or explicitly approve this overflow path. No answer has been received;
the preselected UI option is not consent. **No alternate placement was used.**

Job 33 remains healthy on the only eight-GPU allocation, with source buffers
ample and approximately 0.70 TiB free on Weka. The existing eight-stream loop is
caught up with completed output and continues polling. Every disk guard remains
enabled. No numerical, index or storage-policy change, generation retry, alternate
placement or duplicate submission was required.

### Index-derived remaining-coordinate storage envelope

A read-only sizing pass after job 32 reverified the frozen campaign SHA-256 and
every remaining CSV SHA-256, then summed `prompt_atom_count * generation_budget`
for jobs **33–65**. Their **654,806 structures** and **654,806,000 attempts** have
at most **23,530,447,000 accepted coordinate atom rows** if every scheduled attempt
succeeds with the frozen topology. Float32 XYZ values therefore require at most
**282,365,364,000 bytes** before storage padding and other payloads.

This is an upper bound on raw coordinate values, **not the complete dataset**:
it excludes Zarr chunk padding, topology, Parquet, manifests and raw failure-token
records. The durable jobs-0–32 payload has **4.9349% overhead relative to its raw
coordinate values**. Allowing **15%** for planning gives **324,720,168,600 bytes**
remaining, approximately **325 GB**, and approximately **515 GB** for the full
campaign including already-durable output. Future overhead and failure-token
compression can differ; these complete-payload figures are estimates, not bounds.

Evidence, per-job counts and caveats are in
`remaining-coordinate-storage-envelope-after-job32.json`. Current Weka headroom
of approximately **770 GB** is sufficient for this estimate plus the unchanged
**64 GB free-space floor**, but is shared and not reserved. The overflow question
remains a contingency; no storage destination, disk guard, index or generation
parameter was changed, and no additional GPU attempts were made for this audit.

### Twentieth 1,000-attempt-tier job passed; more than half of scheduled attempts

Task **10615_33** completed with exit code **0:0** at **01:19:27 UTC on 2026-12-02**
in **55 minutes 29 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,851,835 accepted geometries**, **140,102 graph mismatches**, **8,062 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **27.5763%**. Reports are copied to YSU `control/job-0033`;
evidence is `job-0033-generation_gate.json`.

Its **16 sealed shards**, **7,032,450,605 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0033-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 33: **1,129,123 structures**, **637,404,150
attempts**, **631,837,895 accepted geometries**, **5,566,255 recorded failures**,
**384 shards** and **197,341,401,321 bytes**. This exceeds half of the frozen
**1,272,210,150 scheduled attempts**. The remaining **634,806 structures** all have
1,000-attempt budgets. Jobs **0–32 remain fully durable**; only completed source
job 33 awaits verified offload and destination audits.

Task **10615_34** started at **01:19:58 UTC** on `b200-8d`, numeric allocation
**11649**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
pull loop is copying the four job-33 shards discovered in its first snapshot;
remaining sealed files will enter its next pass. Source buffers remain ample,
and Weka has approximately 0.67 TiB free. Current headroom remains sufficient for
the documented storage estimate and free-space floor. Overflow approval remains
pending and no alternate destination has been used. No numerical, index or
storage-policy change, generation retry or duplicate submission was required.

### Job 33 durable; more than half of all attempts fully verified

By approximately **02:05 UTC on 2026-12-02**, job 33's **16 shards**,
**7,032,450,605 bytes**, had completed verified offload and acknowledged source
reclamation. Its standard reader audit passed checksums, all **20,000,000** attempt
joins and finite float32 coordinates. Its **564,102,063 coordinate atom rows**
reconcile with cumulative coverage.

Jobs **0–33** passed the cumulative completion audit: **1,129,123 structures**,
**637,404,150 attempts**, **631,837,895 accepted geometries**, **5,566,255 recorded
failures**, **15,677,364,110 coordinate atom rows**, **384 shards** and
**197,341,401,321 bytes**. Evidence is `job-0033-coordinate_audit.json`,
`jobs-0000-0033-completion_audit.json` and `jobs-0000-0033-production_checkpoint.json`.
This partial durable gate leaves **634,806,000 scheduled attempts** beyond it.
The retained sealed-source backlog reached **zero** by **02:03 UTC**.

Job 34 remains healthy on the only eight-GPU allocation. The existing eight-stream
loop continues polling for new sealed output without a restart. Source buffers
are ample; shared Weka free space is approximately **0.60 TiB**, still above the
documented remaining-payload planning estimate plus its unchanged free-space floor.
Overflow approval remains pending, and no alternate destination has been used.
No numerical, index or storage-policy change, generation retry or duplicate
submission was required.

### Twenty-first 1,000-attempt-tier job passed

Task **10615_34** completed with exit code **0:0** at **02:14:05 UTC on 2026-12-02**
in **54 minutes 7 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,878,970 accepted geometries**, **116,692 graph mismatches**, **4,337 parse
errors** and **one no-span output**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **30.6315%**. Reports are copied to YSU `control/job-0034`;
evidence is `job-0034-generation_gate.json`.

Its **16 sealed shards**, **7,169,570,658 bytes**, independently passed native
checksums and exact frozen CSV ligand/rank coverage. Counts reconcile with all
worker reports; evidence is `job-0034-source_validation.json`. Verified offload
and standard-reader destination coordinate checks remain pending.

Generation is complete through job 34: **1,149,123 structures**, **657,404,150
attempts**, **651,716,865 accepted geometries**, **5,687,285 recorded failures**,
**400 shards** and **204,510,971,979 bytes**. The remaining **614,806 structures**
all have 1,000-attempt budgets. Jobs **0–33 remain fully durable**; only completed
source job 34 awaits verified offload and destination audits.

Task **10615_35** started at **02:14:21 UTC** on `b200-8d`, numeric allocation
**11650**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
eight-stream loop is copying job 34 without a stall. Source buffers remain ample,
while shared Weka headroom has fallen to approximately **0.50 TiB**. This is still
sufficient for the documented remaining-payload planning estimate and free-space
floor, but is not reserved capacity. Every disk guard remains enabled; overflow
approval is still pending and no alternate destination has been used. No numerical,
index or storage-policy change, generation retry or duplicate submission was required.

### Job 34 durably verified; late job-35 startup recovered without intervention

By approximately **02:36 UTC on 2026-12-02**, job 34's **16 shards**,
**7,169,570,658 bytes**, had completed verified offload and acknowledged source
reclamation. Its standard reader audit passed checksums, all **20,000,000** attempt
joins and finite float32 coordinates. Its **576,490,130 coordinate atom rows**
reconcile with cumulative coverage.

Jobs **0–34** passed the cumulative completion audit: **1,149,123 structures**,
**657,404,150 attempts**, **651,716,865 accepted geometries**, **5,687,285 recorded
failures**, **16,253,854,240 coordinate atom rows**, **400 shards** and
**204,510,971,979 bytes**. Evidence is `job-0034-coordinate_audit.json`,
`jobs-0000-0034-completion_audit.json` and `jobs-0000-0034-production_checkpoint.json`.
This partial durable gate leaves **614,806,000 scheduled attempts** beyond it.
The retained sealed-source backlog reached **zero** by **02:36 UTC**.

Job 35 initially reported progress from seven ranks. A bounded, read-only log
check observed late kernel autotuning/CUDA graph capture completing without an
exception. By **02:21:42 UTC**, **7:21** after launch, all eight ranks reported
progress; rank 7 was the late reporter. No restart, configuration change or retry
was performed. The precise cause of the startup timing difference was not
established. Evidence is `job-0035-startup_observation.json`.

All eight ranks now continue progressing normally on the only eight-GPU allocation.
The unchanged eight-stream loop is caught up with completed generation and keeps
polling. Source buffers remain ample. Shared Weka free space has varied sharply,
including another observed increase, and is currently approximately **0.37 TiB**.
All disk guards remain enabled, overflow approval is still pending, and no alternate
destination has been used. No numerical, index or storage-policy change, generation
retry or duplicate submission was required.

### Twenty-second 1,000-attempt-tier job passed; operational observations preserved

Task **10615_35** completed with exit code **0:0** at **03:21:17 UTC on 2026-12-02**
in **1 hour 6 minutes 56 seconds**: **20,000 structures**, **20,000,000 terminal
attempts**, **19,846,664 accepted geometries**, **146,534 graph mismatches** and
**6,802 parse errors**. All eight reports passed frozen configuration, source,
per-rank count, group-size, no-postprocessing and distinct-GPU checks. Minimum
free VRAM was **28.6147%**. Reports are copied to YSU `control/job-0035`; evidence
is `job-0035-generation_gate.json`.

A read-only source audit waited for the eighth completion report, then checked
all **16 sealed shards**, **7,176,698,787 bytes**, before early offload cleanup
could reclaim them. Native checksums, exact frozen CSV ligand/rank coverage and
worker counts passed. No additional GPU attempts were issued. Evidence is
`job-0035-source_validation.json`; destination coordinate checks remain pending.

Generation is complete through job 35: **1,169,123 structures**, **677,404,150
attempts**, **671,563,529 accepted geometries**, **5,840,621 recorded failures**,
**416 shards** and **211,687,670,766 bytes**. The remaining **594,806 structures**
all have 1,000-attempt budgets. Jobs **0–34 remain fully durable**; only completed
source job 35 awaits verified offload and destination audits.

Rank 7 progressed more slowly after its later startup. Its reported
`generation_seconds` was **3,572.3 s**, versus **3,049.0 s** mean for ranks 0–6;
its reported start was approximately **148.2 s** after their median. A read-only
GPU snapshot found broadly comparable temperatures/clocks, not a confirmed cause.
The diagnostic Slurm step **10615_35.1** completed **0:0** in three seconds. No
inference parameter, node setting, seed or budget was changed and no generation
was restarted. Evidence is `job-0035-gpu_health_snapshot.json` and the immutable
per-rank completion reports.

One monitoring SSH subprocess exceeded its 40-second timeout. A direct controller
check succeeded immediately, and normal polling resumed without restarting the
monitor, transfer loop or generation. The exact cause was not established.
Evidence is `job-0035-monitor_observation.json`. Sealed-file counts were not used
as a substitute for all eight completion reports: counts can include trailing
shards, and final counts/coverage passed independently.

Task **10615_36** started at **03:21:21 UTC** on `b200-8d`, numeric allocation
**11651**, with the same **20,000-structure/20,000,000-attempt** budget. The existing
eight-stream loop has finished its first job-35 pass and will discover the remaining
sealed files. Weka headroom recovered again through shared-filesystem activity;
no unrelated data was removed by this operator. Source buffers are ample, disk
guards remain enabled, and overflow approval is still pending. No alternate
destination, numerical/index/storage-policy change, generation retry or duplicate
submission was required.

### Job 35 durably verified

By approximately **03:49 UTC on 2026-12-02**, job 35's **16 shards**,
**7,176,698,787 bytes**, had completed verified offload and acknowledged source
reclamation. Its standard reader audit passed checksums, all **20,000,000** attempt
joins and finite float32 coordinates. Its **575,553,256 coordinate atom rows**
reconcile with cumulative coverage.

Jobs **0–35** passed the cumulative completion audit: **1,169,123 structures**,
**677,404,150 attempts**, **671,563,529 accepted geometries**, **5,840,621 recorded
failures**, **16,829,407,496 coordinate atom rows**, **416 shards** and
**211,687,670,766 bytes**. Evidence is `job-0035-coordinate_audit.json`,
`jobs-0000-0035-completion_audit.json` and `jobs-0000-0035-production_checkpoint.json`.
This partial durable gate leaves **594,806,000 scheduled attempts** beyond it.
The retained sealed-source backlog reached **zero** by **03:48 UTC**.

The native checkout was rechecked clean at exactly
`64c7a1e4bb0bc4071349e239d8ed4aa0559e1677` at approximately **03:47 UTC**.
Job 36 remains healthy on the only eight-GPU allocation; all eight ranks are
reporting progress. The unchanged eight-stream loop is caught up with completed
output and continues polling. Source buffers are ample; shared Weka headroom is
approximately **0.62 TiB**, with every guard enabled. Overflow approval remains
pending, and no alternate destination has been used. No numerical, index or
storage-policy change, generation retry or duplicate submission was required.

### Twenty-third 1,000-attempt-tier job passed; different rank lag observed

Task **10615_36** completed with exit code **0:0** at **04:27:53 UTC on 2026-12-02**
in **1 hour 6 minutes 32 seconds**: **20,000 structures**, **20,000,000 terminal
attempts**, **19,850,998 accepted geometries**, **141,486 graph mismatches**,
**7,515 parse errors** and **one no-span failure**. All eight reports passed frozen
configuration, source, per-rank count, group-size, no-postprocessing and distinct-GPU
checks. Minimum free VRAM was **27.1564%**. Reports are copied to YSU
`control/job-0036`; evidence is `job-0036-generation_gate.json`.

A read-only audit waited for all eight completion reports and checked all
**16 sealed shards**, **7,282,600,239 bytes**, before offload reclamation. Native
checksums, exact frozen CSV ligand/rank coverage and worker counts passed.
Evidence is `job-0036-source_validation.json`. No additional GPU attempts were
issued. Destination transfer and standard-reader coordinate checks remain pending.

Generation is complete through job 36: **1,189,123 structures**, **697,404,150
attempts**, **691,414,527 accepted geometries**, **5,989,623 recorded failures**,
**432 shards** and **218,970,271,005 bytes**. Jobs **0–35 remain fully durable**;
the remaining **574,806 structures** all have 1,000-attempt budgets.

Rank 2 was the last worker this time, rather than job 35's rank 7. Read-only
process/UUID mapping showed these workers used **different physical GPUs**.
The lagging device snapshot showed maximum memory clock and no active hardware,
thermal or power-brake slowdown reason. This snapshot does not establish the
timing difference's cause or exclude all hardware problems. Evidence is
`job-0036-gpu_rank_health_snapshot.json` and
`job-0036-rank_timing_comparison.json`. Diagnostic Slurm step **10615_36.1** passed
**0:0** in two seconds. No settings, seeds, budgets or generation were changed.

Task **10615_37** started at **04:28:21 UTC**, numeric allocation **11652**, on
`b200-8d`, with the same **20,000-structure/20,000,000-attempt** budget. Shared
Weka headroom is approximately **0.56 TiB**, source buffers remain ample, and the
unchanged eight-stream loop is progressing. All disk guards remain enabled;
overflow approval remains pending and no alternate destination has been used.
No numerical, index or storage-policy change, generation retry or duplicate
submission was required.

### Job 36 durably verified

By approximately **05:06 UTC on 2026-12-02**, all **16 job-36 shards**,
**7,282,600,239 bytes**, completed verified offload and acknowledged source
reclamation. Its standard-reader audit passed checksums, all **20,000,000** attempt
joins, offsets and finite float32 coordinates. The **584,377,244 coordinate atom
rows** reconcile with cumulative coverage.

Jobs **0–36** passed the cumulative completion audit: **1,189,123 structures**,
**697,404,150 attempts**, **691,414,527 accepted geometries**, **5,989,623 recorded
failures**, **17,413,784,740 coordinate atom rows**, **432 shards** and
**218,970,271,005 bytes**. Evidence is `job-0036-coordinate_audit.json`,
`jobs-0000-0036-completion_audit.json` and `jobs-0000-0036-production_checkpoint.json`.
This partial durable gate leaves **574,806,000 scheduled attempts** beyond it.
The sealed-source backlog reached **zero** by **05:06 UTC**.

Job 37 remains healthy on the only eight-GPU allocation, with all eight workers
progressing. The unchanged eight-stream loop is caught up with completed generation.
Source buffers remain ample and shared Weka headroom is approximately **0.48 TiB**.
Every disk guard remains enabled; overflow approval is still pending, and no
alternate destination has been used. No numerical, index or storage-policy change,
generation retry or duplicate submission was required.

### Twenty-fourth 1,000-attempt-tier job passed

Task **10615_37** completed with exit code **0:0** at **05:24:16 UTC on 2026-12-02**
in **55 minutes 55 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,882,788 accepted geometries**, **112,391 graph mismatches**, **4,820 parse
errors** and **one no-span failure**. All eight reports passed frozen configuration,
source, per-rank count, group-size, no-postprocessing and distinct-GPU checks.
Minimum free VRAM was **30.0000%** (rounded). Reports are copied to YSU
`control/job-0037`; evidence is `job-0037-generation_gate.json`.

Native source checksums, exact frozen CSV ligand/rank coverage and worker counts
passed for all **16 shards**, **7,407,957,257 bytes**. Evidence is
`job-0037-source_validation.json`. No additional GPU attempts were issued.
Destination transfer and standard-reader coordinate checks remain pending.

Generation is complete through job 37: **1,209,123 structures**, **717,404,150
attempts**, **711,297,315 accepted geometries**, **6,106,835 recorded failures**,
**448 shards** and **226,378,228,262 bytes**. Jobs **0–36 remain fully durable**;
the remaining **554,806 structures** all have 1,000-attempt budgets.

Task **10615_38** started at **05:24:21 UTC**, numeric allocation **11653**, on
`b200-8d`, with the same **20,000-structure/20,000,000-attempt** budget. The unchanged
eight-stream loop is copying sealed job-37 output. Source buffers remain ample;
shared Weka headroom is approximately **0.45 TiB**, with all guards enabled.
Overflow approval remains pending and no alternate destination has been used.
No numerical, index or storage-policy change, generation retry or duplicate
submission was required.

### Job 37 durably verified

By approximately **05:58 UTC on 2026-12-02**, all **16 job-37 shards**,
**7,407,957,257 bytes**, completed verified offload and acknowledged source
reclamation. Its standard-reader audit passed checksums, all **20,000,000** attempt
joins, offsets and finite float32 coordinates. Its **596,483,640 coordinate atom
rows** reconcile with cumulative coverage.

Jobs **0–37** passed the cumulative completion audit: **1,209,123 structures**,
**717,404,150 attempts**, **711,297,315 accepted geometries**, **6,106,835 recorded
failures**, **18,010,268,380 coordinate atom rows**, **448 shards** and
**226,378,228,262 bytes**. Evidence is `job-0037-coordinate_audit.json`,
`jobs-0000-0037-completion_audit.json` and `jobs-0000-0037-production_checkpoint.json`.
This partial durable gate leaves **554,806,000 scheduled attempts** beyond it.
The sealed-source backlog reached **zero** by **05:58 UTC**.

Job 38 remains healthy on the only eight-GPU allocation, with all eight workers
progressing. The unchanged eight-stream loop is caught up with completed generation.
Source buffers remain ample; shared Weka headroom is approximately **0.38 TiB**.
All disk guards remain enabled. Overflow approval is still pending and no alternate
destination has been used. No numerical, index or storage-policy change, generation
retry or duplicate submission was required.

### Twenty-fifth 1,000-attempt-tier job passed

Task **10615_38** completed **0:0** at **06:22:10 UTC on 2026-12-02**, in
**57 minutes 49 seconds**: **20,000 structures**, **20,000,000 terminal attempts**,
**19,848,714 accepted geometries**, **143,698 graph mismatches** and **7,588 parse
errors**. All eight reports passed frozen configuration, source, per-rank count,
group-size, no-postprocessing and distinct-GPU checks. Minimum free VRAM was
**28.5427%**. Reports are copied to YSU `control/job-0038`; evidence is
`job-0038-generation_gate.json`.

Native checksums, exact frozen CSV ligand/rank coverage and worker counts passed
for all **16 shards**, **7,414,564,738 bytes**. Evidence is
`job-0038-source_validation.json`; destination audits remain pending.
Generation is complete through job 38: **1,229,123 structures**, **737,404,150
attempts**, **731,146,029 accepted geometries**, **6,258,121 recorded failures**,
**464 shards** and **233,792,793,000 bytes**. Jobs **0–37 remain fully durable**.
The remaining **534,806 structures** all have 1,000-attempt budgets.

### Python-build startup incident; scoped environment recovery and isolated retry

Original tasks **10615_39–42** failed during `during_tokenizer_import`, before
tokenizer/model engine construction, with `Package-distribution cache belongs to
another Python environment`. No generation progress, completion reports or sealed
shards were produced for those jobs. The remaining **10615_43–65** tasks were held
to stop further startup failures. Original logs are retained on Firebird and copied
to YSU `startup-failure-logs/`; these are infrastructure failures, not terminal
model-output failures or completed campaign jobs.

CPU-only diagnostic **11658** established that the compute node's system Python
was now **3.12.3, built November 25**, while the immutable cache expected the
qualified **3.12.3, built August 31**. Package versions and the native metadata
helper checksum still matched. The precise external cause of the system build
change was not established. No global interpreter or node setting was changed by
this operator.

The controller retained the August-build interpreter. A copy was pinned at
`/mnt/fs2/casf-chembl34/final-generation/interpreter/cpython-3.12.3-e50d468e8b0adfb0/python3.12`,
SHA256 `e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f`.
Only the project Qwen venv's `bin/python` symlink was repointed to this copy; its
old `/usr/bin/python3.12` link is preserved as `python.system-link-before-20261202`.
CPU-only recheck **11659** passed the unchanged cache guard with the exact expected
prefix/build. Full staged-input preflight **11660** passed every campaign CSV,
model/decoder checksum, native source and dependency version check. The cache,
resolved config, native checkout, scientific settings, seeds and budgets remain
unchanged. No new bitwise replay is claimed and diagnosis issued no GPU attempts.
Evidence is `interpreter-recovery-20261202.json` and
`interpreter-recovery-preflight.json`.

Only campaign job **39** was resubmitted, as **11661_39**, on eight B200s at
**06:30:29 UTC**. It passed the previous failure point and is initializing; its
successful completion gate remains pending. Keep originals 43–65 held until this
retry passes, then serialize retries 40–42 before releasing the held original
tasks. Preserve original failed accounting and logs. All retries use the same
production run ID; never run two eight-GPU allocations concurrently.

The read-only monitor was restarted to cover both arrays, explicitly retaining
the four acknowledged startup failures as **pending recovery**, not hiding or
marking them successful. Its script and array control are in the YSU run directory.
The existing eight-stream/64-GB-floor transfer loop was not restarted.

Shared Weka headroom continues falling. The remaining raw-coordinate envelope
after job 37 is **247,361,208,000 bytes**; a 15% planning allowance is
**284,465,389,200 bytes**, not a complete payload bound. A fresh storage question
was sent at approximately **06:22 UTC**, with Weka free **370,334,142,464 bytes**
and the separate `/data/mbedrosian` filesystem free **348,691,365,888 bytes**.
There is no approval response. All guards remain enabled and no alternate
destination has been used. Source buffers remain ample if guarded offload pauses.

### Job 38 durably verified; job-39 retry progressing after environment restoration

By approximately **06:55 UTC on 2026-12-02**, all **16 job-38 shards**,
**7,414,564,738 bytes**, completed verified offload and acknowledged source
reclamation. Its standard-reader audit passed checksums, all **20,000,000** attempt
joins, offsets and finite float32 coordinates. Its **595,461,420 coordinate atom
rows** reconcile with cumulative coverage.

Jobs **0–38** passed the cumulative completion audit: **1,229,123 structures**,
**737,404,150 attempts**, **731,146,029 accepted geometries**, **6,258,121 recorded
failures**, **18,605,729,800 coordinate atom rows**, **464 shards** and
**233,792,793,000 bytes**. Evidence is `job-0038-coordinate_audit.json`,
`jobs-0000-0038-completion_audit.json` and `jobs-0000-0038-production_checkpoint.json`.
This partial durable gate leaves **534,806,000 scheduled attempts** beyond it.
The sealed-source backlog reached **zero** by **06:55 UTC**.

Retry **11661_39** passed the previous startup failure point, and all eight workers
are now generating without errors or stalls. This is progress, not a completed
recovery gate. Original tasks 43–65 remain held, and retries 40–42 are not yet
submitted. The monitor covers both arrays and retains the four original failed
starts explicitly. The qualified interpreter pin and unchanged frozen cache/config
remain in use; no further environment change was needed.

The original eight-stream loop is caught up with completed generation. Source
buffers remain ample. Shared Weka headroom has fallen to approximately **0.22 TiB**;
this is below the remaining-payload planning allowance plus the 64-GB safety
reserve, but transfers remain above their live guard. Overflow approval is still
pending, no alternate destination has been used, and every disk guard remains
enabled. Guarded offload may pause while source copies remain retained.

### Job 39 retry passed; serialized recovery jobs 40–42 submitted

Retry **11661_39** completed **0:0** at **07:29:56 UTC on 2026-12-02**, in
**59 minutes 27 seconds**. All eight frozen-config/source/GPU/count checks passed:
**20,000 structures**, **20,000,000 terminal attempts**, **19,852,316 accepted
geometries**, **139,949 graph mismatches**, **7,734 parse errors** and **one no-span
failure**. Minimum free VRAM was **26.3754%**. Its gate explicitly records the
successful retry ID and failed original **10615_39**; original failed accounting
and logs remain preserved. Reports are copied to YSU `control/job-0039`.

The source audit waited for all eight completion reports, then passed native
checksums, exact frozen CSV ligand/rank coverage and worker counts for all
**16 shards**, **7,503,911,678 bytes**. Evidence is `job-0039-generation_gate.json`
and `job-0039-source_validation.json`. No diagnostic/top-up attempts were added.
The project-local qualified interpreter restored the unchanged cache/config path;
no numerical, index, seed or budget change was needed. Destination transfer and
standard-reader coordinate checks remain pending.

Generation is complete through job 39: **1,249,123 structures**, **757,404,150
attempts**, **750,998,345 accepted geometries**, **6,405,805 recorded failures**,
**480 shards** and **241,296,704,678 bytes**. Jobs **0–38 remain fully durable**;
the remaining **514,806 structures** all have 1,000-attempt budgets.

Only after job 39's generation/source gate passed, retries **40–42** were submitted
as **11662**, with **%1** concurrency and the original production run ID.
Task **11662_40**, numeric allocation **11663**, started at **07:31:34 UTC** on
`b200-8d`. **Original tasks 43–65 remain held** until this serialized recovery
array has passed and released its GPU allocation. Never overlap the original and
retry arrays' eight-GPU allocations.

The read-only monitor now covers all three arrays and separately records
historical startup failures and per-job recovery status. Current script:
`campaign-monitor-20261202-recovery-status.py`; dynamic control:
`monitor-array-control.json`, both in the YSU run directory. The earlier monitor
scripts remain as historical artifacts. The original eight-stream/64-GB-floor
transfer loop remains running without restart. Source buffers remain ample;
Weka free space is approximately **174 GiB**, so all guards remain enabled.
Overflow approval is still pending and no alternate destination has been used.

### Job 39 durably verified; job-40 monitoring timeout recovered without intervention

By approximately **07:54 UTC on 2026-12-02**, all **16 job-39 shards**,
**7,503,911,678 bytes**, completed verified offload and acknowledged source
reclamation. Its standard-reader audit passed checksums, all **20,000,000** attempt
joins, offsets and finite float32 coordinates. Its **602,756,880 coordinate atom
rows** reconcile with cumulative coverage. This completes recovery of campaign
job 39, without changing the original failed Slurm accounting.

Jobs **0–39** passed the cumulative completion audit: **1,249,123 structures**,
**757,404,150 attempts**, **750,998,345 accepted geometries**, **6,405,805 recorded
failures**, **19,208,486,680 coordinate atom rows**, **480 shards** and
**241,296,704,678 bytes**. Evidence is `job-0039-coordinate_audit.json`,
`jobs-0000-0039-completion_audit.json` and `jobs-0000-0039-production_checkpoint.json`.
This partial durable gate leaves **514,806,000 scheduled attempts** beyond it.
The sealed-source backlog reached **zero** by **07:54 UTC**.

One monitoring SSH connection timed out during banner exchange at approximately
**07:45 UTC**. A direct SSH check completed in **0.229 s**, confirmed job 40 still
running, and observed active transfers. Normal structured polling resumed by
**07:46:31 UTC**, with all eight workers advancing. The cause was not established.
No generation/transfer restart or network/SSH setting change was made. Evidence is
`job-0040-monitor_observation.json`.

Task **11662_40** remains healthy on the only eight-GPU allocation; retries 41–42
are queued behind it. Originals 43–65 remain held. The monitor now marks job 39
durable independently of its historical failed original. The original eight-stream
loop is caught up with completed output. Source buffers remain ample; Weka free
space is approximately **142 GiB**. Every disk guard remains enabled; overflow
approval is still pending and no alternate destination has been used.

### Job 40 retry passed; destination guard crossed during shared-capacity depletion

Retry **11662_40** completed **0:0** at **08:29:19 UTC on 2026-12-02**, in
**57 minutes 45 seconds**. All eight frozen-config/source/GPU/count checks passed:
**20,000 structures**, **20,000,000 terminal attempts**, **19,916,183 accepted
geometries**, **78,893 graph mismatches**, **4,923 parse errors** and **one no-span
failure**. Minimum free VRAM was **30.1592%**. Its gate records the successful retry
and failed original **10615_40**; failed accounting/logs are preserved. Reports are
copied to YSU `control/job-0040`.

The source audit waited for all eight completion reports, then passed native
checksums, exact frozen CSV ligand/rank coverage and worker counts for all
**16 shards**, **7,645,646,010 bytes**. Evidence is `job-0040-generation_gate.json`
and `job-0040-source_validation.json`. No diagnostic/top-up attempts were added.
Destination transfer and standard-reader audits remain pending.

Generation is complete through job 40: **1,269,123 structures**, **777,404,150
attempts**, **770,914,528 accepted geometries**, **6,489,622 recorded failures**,
**496 shards** and **248,942,350,688 bytes**. Jobs **0–39 remain fully durable**.
The remaining **494,806 structures** all have 1,000-attempt budgets.
Task **11662_41**, numeric allocation **11664**, started at **08:29:21 UTC** on
`b200-8d`; retry 42 follows serially. Originals 43–65 remain held until this
recovery array completes successfully and releases its GPU allocation.

Weka free space crossed below the **64,000,000,000-byte floor** by
**08:23:07 UTC** (approximately **58.34 GiB** free), then fell to approximately
**6 GiB** by **08:31 UTC**, through shared-filesystem activity. No unrelated files
were removed or node/network/storage settings changed by this operator. The
unchanged guard blocks new copies below the floor; four copies already in flight
can continue, with source retained until verified receipts. A full-disk transfer
failure leaves resumable partials, not a successful publication.

A fresh storage request was sent after the threshold crossing, with Weka free
**26,126,503,936 bytes** and the separate `/data/mbedrosian` filesystem free
**348,591,751,168 bytes**. No approval response has arrived, and no alternate
destination has been used. Evidence is `job-0040-storage_guard_crossing.json` and
`storage-headroom-question-job40-floor.json`. Source buffers remain ample, so
generation continues safely while destination delivery is capacity-constrained.
Keep every guard enabled; do not infer consent from a preselected answer.

By **08:38 UTC**, Weka reported **zero free space**. The transfer loop remained
alive and its subsequent pass explicitly deferred at the unchanged destination
floor. No active copy subprocess remained. Job 40 still had **zero verified
destination receipts**, all **16 source shards** were retained, and four partial
destination trees totaled **2,956,838,757 bytes**. A definitive error from the
preceding in-flight pass was not established from the retained log; do not invent
an rsync exit code or successful publication. Evidence is
`job-0040-offload_deferred.json`, captured just before headroom reached zero.

All eight job-41 workers continued generating without errors. Retained partials
remaining unchanged while the destination guard is active are expected, not an
inference stall. No guard bypass, loop restart, unrelated cleanup, alternate
destination or new environment change was performed. Await headroom or explicit
user direction while preserving safe source-side generation.

### Job 41 retry passed; small control metadata cached while Weka remains full

Retry **11662_41** completed **0:0** at **09:29:06 UTC on 2026-12-02**, in
**59 minutes 45 seconds**. All eight frozen-config/source/GPU/count checks passed:
**20,000 structures**, **20,000,000 terminal attempts**, **19,887,800 accepted
geometries**, **104,601 graph mismatches** and **7,599 parse errors**. Minimum free
VRAM was **28.1675%**. Its gate records successful retry **11662_41** and failed
original **10615_41**; original failed accounting/logs remain preserved.

The source audit waited for all eight completion reports, then passed native
checksums, exact frozen CSV ligand/rank coverage and worker counts for all
**16 shards**, **7,652,785,763 bytes**. No diagnostic/top-up attempts were added.
Because Weka is full, the small control reports and proof JSONs are cached at
`/tmp/casf-final-generation-ops-poOiMP/control/job-0041`,
`/tmp/casf-final-generation-ops-poOiMP/job-0041-generation_gate.json` and
`/tmp/casf-final-generation-ops-poOiMP/job-0041-source_validation.json`.
These are operator metadata, **not an alternate generated-payload destination**.
Mirror their exact bytes to the approved YSU run directory once it has headroom;
do not delete the cache before verifying that publication. Destination transfer
and standard-reader audits remain pending for jobs 40–41.

Generation is complete through job 41: **1,289,123 structures**, **797,404,150
attempts**, **790,802,328 accepted geometries**, **6,601,822 recorded failures**,
**512 shards** and **256,595,136,451 bytes**. Jobs **0–39 remain fully durable**.
Jobs **40–41** retain **32 validated source shards**, **15,298,431,773 bytes**;
the remaining **474,806 structures** all have 1,000-attempt budgets.

Task **11662_42** started at **09:29:21 UTC** on `b200-8d`, numeric allocation
**11662** (the final array task uses its parent allocation ID). It is initializing
without errors. After this retry's generation/source gate passes and its GPU
allocation exits, release held originals **10615_43–65**. Keep one eight-GPU
allocation globally; destination capacity does not justify duplicating generation.

The read-only monitor now reads its control JSON from the metadata cache, since
the Weka control file cannot safely be updated while full. Current script and
control: `campaign-monitor-cached-controls.py` and `monitor-array-control.json`
under that cache. Its capacity check explicitly still targets **Weka**, not the
temporary metadata filesystem. The older scripts are retained. The original
eight-stream/64-GB-floor pull loop was not restarted and remains guard-deferred.
Weka still reports approximately zero free space; native buffers remain ample.
Overflow approval is still pending, and no alternate payload destination, guard
bypass, unrelated cleanup, numerical/index/seed/budget or further environment
change was performed.

At **09:35:58 UTC**, observed Weka headroom returned above the floor to
approximately **76.31 GiB**, without cleanup or a destination change by this
operator. The existing pull loop automatically resumed, and partial trees began
advancing. This is shared capacity, not a reservation or an established cause of
the recovery. Overflow approval remains pending.

Job 41's **ten** cached control/gate files were mirrored to the approved YSU run
directory and their SHA256s checked for exact equality. Evidence is
`job-0041-metadata_mirror.json`. The monitor script/control were also mirrored;
the local metadata cache remains in place for monitoring and future interruptions.
The temporary Git commit failure was caused by the same full Weka filesystem:
although the worktree files are under `/home`, the shared Git metadata is on Weka.
Documentation edits were preserved in the worktree and as
`/tmp/casf-final-generation-ops-poOiMP/pending-documentation-job41.patch` before
retrying the commit after headroom returned. No generated payload was redirected
to the metadata cache or any unapproved destination.

### Full-sized partial corruption caught; guarded checksum-retry fix tested

After offload resumed, job 41's full shard set passed the standard-reader audit:
**20,000,000** attempt joins, checksums, finite float32 coordinates and
**616,521,800 coordinate atom rows**. Its cumulative 0–41 coverage audit correctly
remained incomplete because two job-40 shards were still unpublished: **4,240
structures**, **4,240,000 attempts**. Do not mark the contiguous durable checkpoint
complete or regenerate those structures.

The two retained partials, `shard_j0040_r02_00000` and
`shard_j0040_r06_00000`, had their full expected sizes but failed SHA256 validation.
A complete local scan found exactly **one bad file per shard**:
`coordinates.zarr/92.0`, **786,432 bytes** each. Both bad copies were all zero.
Fresh native validation passed every source payload checksum, including the two
original chunks, and the local/source checksum manifests matched. Evidence is
`job-0040-corrupt_partial_diagnosis.json`. The exact cause of the bad destination
bytes was not conclusively established; they were observed after Weka filled
during transfer. No corrupt shard was published or acknowledged for source reclaim.

The old append-only retry did not repair already full-sized bytes. The YSU-only
puller now catches a failed shard validation, rechecks the unchanged disk floor,
and makes **one bounded checksum-based retry without append mode**, then validates
again before publication. Invalid second copies still fail, and source remains
retained. The generation source, resolved config, cache, model, seeds, budgets and
coordinate values were not changed. No GPU attempts were issued for this repair.

Three regression cases failed before the fix and passed afterward: successful
repair, persistent corruption without publication, and insufficient space before
repair. All **69 final-generation tests** passed. Full `pytest`: **536 passed,
one skipped, two known pre-existing missing-dashboard-asset/table failures**.
The full suite created an empty SQLite placeholder; only that newly created
zero-byte test artifact was removed. The owned transfer loop was stopped with
`STOP_PULL` before changing its Python module; GPU generation and read-only
monitoring continued. Live repair/publication verification remains pending.

### Checksum repair verified live; jobs 40–41 fully durable

The tested transfer fix was committed/pushed as **1fee393bd**. The old owned pull
loop exited after its stop marker; exactly one replacement was started with the
same **eight streams**, **64,000,000,000-byte floor**, run ID and Weka destination.
The native generation checkout remained pinned and no scientific setting changed.

Its first pass repaired and published both withheld job-40 shards in
**17.106 s**, covering **1,619,945,240 bytes of final shard payload**. That is a
logical publication count, **not measured network throughput**: most bytes were
already in the partials. Both formerly zero-filled chunks now match their original
source SHA256s exactly. Full shard validation and destination receipts passed.
Evidence is `job-0040-repair_verified.json`. No GPU attempts, coordinate edits,
minimization or checksum bypass were used. Acknowledged source copies were
reclaimed; the sealed-source backlog reached **zero by 10:01 UTC**.

Job 40's standard-reader audit passed all **20,000,000** attempt joins, checksums,
finite float32 coordinates and **617,401,673 coordinate atom rows**. The 0–40
coverage audit passed: **1,269,123 structures**, **777,404,150 attempts**,
**770,914,528 accepted geometries**, **6,489,622 failures**,
**19,825,888,353 coordinate atom rows**, **496 shards** and
**248,942,350,688 bytes**. Evidence is `job-0040-coordinate_audit.json`,
`jobs-0000-0040-completion_audit.json` and `jobs-0000-0040-production_checkpoint.json`.

With job 41's previously passed coordinate audit, the refreshed 0–41 coverage
audit also passed. Jobs **0–41 are fully durable**: **1,289,123 structures**,
**797,404,150 attempts**, **790,802,328 accepted geometries**, **6,601,822 failures**,
**20,442,410,153 coordinate atom rows**, **512 shards** and
**256,595,136,451 bytes**. Evidence is `job-0041-coordinate_audit.json`,
`jobs-0000-0041-completion_audit.json` and `jobs-0000-0041-production_checkpoint.json`.
This partial durable gate leaves **474,806,000 scheduled attempts** beyond it.

Task **11662_42** continues without generation errors. Originals 43–65 remain
held until its generation/source gate passes and the retry allocation exits.
Shared Weka headroom subsequently increased to approximately **10.7 TiB**; its
cause was not established and no unrelated cleanup was performed by this operator.
The original approved destination remains in use, all guards remain enabled,
and no overflow payload storage has been approved or used.

### Job 42 retry passed; original tasks 43–65 released without resubmission

Retry **11662_42**, numeric allocation **11662**, completed **0:0** at
**10:39:45 UTC on 2026-12-02**, in **1 hour 10 minutes 24 seconds**. All eight
frozen-config/source/GPU/count checks passed: **20,000 structures**, **20,000,000
terminal attempts**, **19,854,944 accepted geometries**, **135,561 graph mismatches**
and **9,495 parse errors**. Minimum free VRAM was **25.9478%**. Seven ranks finished
first; rank 6 continued progressing normally until completion. No restart, extra
GPU attempts or retuning was performed. The gate records successful retry
**11662_42** and failed original **10615_42**. Reports are copied to YSU
`control/job-0042`; evidence is `job-0042-generation_gate.json`.

A read-only native source watcher validated sealed shards as they appeared, before
verified offload could reclaim early shards. After all eight reports existed, it
reconciled those immutable native snapshots against the frozen campaign CSV,
exact ligand/rank assignment, attempts and worker counts. All **16 shards**,
**7,744,944,634 bytes**, passed. Source validation timestamps/paths and its explicit
snapshot mode are retained in `job-0042-source_validation.json`; the source-reclaim
state is deliberately not asserted from old snapshots. The watcher script is
archived as `job-0042-eager-source-audit.py`. No generated payload was copied into
the operator metadata cache. Destination audits are running after the full
sixteen-shard receipt set completed.

Generation is complete through job 42: **1,309,123 structures**, **817,404,150
attempts**, **810,657,272 accepted geometries**, **6,746,878 recorded failures**,
**528 shards** and **264,340,081,085 bytes**. Jobs **0–41 remain fully durable**;
the remaining **454,806 structures** all have 1,000-attempt budgets.

Only after retry 42's generation/source gates passed and the retry allocations
exited, a read-only queue precheck confirmed **zero active campaign allocations**
and exactly **23 held originals**, **10615_43–65**. Those exact tasks were released
from hold. **No new jobs were submitted.** The original array's **%1** throttle
remains in force. Evidence is `original-array-release-after-recovery42.json`.
Original task **10615_43**, numeric allocation **11665**, started at **10:40:58 UTC**
on `b200-8d`, with the frozen **20,000-structure/20,000,000-attempt** budget.

The source watcher, read-only monitor and corrected eight-stream pull loop continue
without changes to native source, model, seeds, index or generation budgets.
Shared Weka headroom is approximately **11.7 TiB**, not reserved capacity. All
guards remain enabled and no unapproved payload destination or unrelated cleanup
was used. Historical failed originals 39–42 remain in accounting; their successful
retries are tracked separately rather than hiding those failures.

### Job 42 durably verified; all four startup-failure retries recovered

By approximately **10:43 UTC on 2026-12-02**, all **16 job-42 shards**,
**7,744,944,634 bytes**, had completed verified offload and acknowledged source
reclamation. Its standard-reader audit passed checksums, all **20,000,000** attempt
joins, offsets, finite float32 coordinates and **622,944,432 coordinate atom rows**.
The 0–42 cumulative coverage audit passed.

Jobs **0–42 are fully durable**: **1,309,123 structures**, **817,404,150 attempts**,
**810,657,272 accepted geometries**, **6,746,878 recorded failures**,
**21,065,354,585 coordinate atom rows**, **528 shards** and
**264,340,081,085 bytes**. Evidence is `job-0042-coordinate_audit.json`,
`jobs-0000-0042-completion_audit.json` and `jobs-0000-0042-production_checkpoint.json`.
This partial durable gate leaves **454,806,000 scheduled attempts** beyond it.
All four failed-startup campaign jobs **39–42** have now completed their successful
retry and durable gates; the failed original accounting is preserved.

Original task **10615_43** is initializing on the sole eight-GPU allocation.
The existing original tasks 44–65 remain queued with **%1** concurrency. The
corrected transfer loop is caught up with completed generation, all guards remain
enabled, and shared Weka headroom is approximately **11.7 TiB**. No new jobs,
unapproved payload destination, unrelated cleanup, further environment change or
scientific-setting/index/budget change was required.

### Job 43 passed and durably verified; original job 44 started

Original **10615_43** completed at **11:40:09 UTC on 2026-12-02**, after **3,551
seconds**, with main, batch and worker step all `COMPLETED/0:0`. Its eight distinct
GPU workers passed the frozen-input/config/count gates: **20,000 structures**,
**20,000,000 terminal attempts**, **19,915,517 accepted geometries**, **78,996 graph
mismatches**, **5,486 parse errors** and **one no-span failure**. Minimum free VRAM
was **29.5506%**. No model-output failures were retried or topped up.

The eager native watcher validated every sealed payload before possible verified
reclamation and reconciled exact ligand/rank/attempt coverage with all eight
completion reports: **16 shards**, **7,877,064,851 bytes**. Full receipt coverage
was reached by approximately **11:43 UTC**. The standard-reader coordinate audit
and cumulative 0–43 coverage audit passed by **11:49 UTC**: checksums, all
**20,000,000** attempt joins, offsets and finite float32 values were checked,
including **637,296,544 coordinate atom rows** for job 43. Source snapshot/reclaim
semantics remain explicit; no historical pending gate was rewritten as a later
destination success.

Jobs **0–43 are fully durable/audited**: **1,329,123 structures**, **837,404,150
attempts**, **830,572,789 accepted geometries**, **6,831,361 recorded failures**,
**21,702,651,129 coordinate atom rows**, **544 shards** and **272,217,145,936
bytes**. Evidence is `job-0043-generation_gate.json`,
`job-0043-source_validation.json`, `job-0043-coordinate_audit.json`,
`jobs-0000-0043-completion_audit.json` and
`jobs-0000-0043-production_checkpoint.json`. The remaining **434,806 structures**
have **434,806,000 scheduled attempts**.

Original **10615_44**, numeric allocation **11666**, started at **11:40:21 UTC**
on `b200-8d`; all eight workers subsequently reported progress without errors.
Jobs 45–65 remain queued under the original **%1** throttle. The job-44 eager source
watcher, read-only monitor and eight-stream/64-GB-floor pull loop remain active.
The sealed-source backlog reached zero; shared Weka headroom is approximately
**12.9 TiB**, not reserved. No resubmission, generation-setting change, native
checkout change, further interpreter change, unapproved storage destination or
unrelated cleanup was needed. The native checkout remains pinned to `64c7a1e4`.

### Job 44 passed and durably verified; original job 45 started

Original **10615_44** completed at **12:41:54 UTC on 2026-12-02**, after **3,693
seconds**. Main, batch and worker step all exited `COMPLETED/0:0`. All eight GPU
workers passed frozen-config/input/count checks: **20,000 structures**,
**20,000,000 terminal attempts**, **19,875,450 accepted geometries**, **115,755
graph mismatches** and **8,795 parse errors**. Minimum free VRAM was **27.9701%**.
No failed model outputs were retried or topped up.

The eager native source watcher reconciled all eight completion reports against
the frozen ligand/rank assignments and validated every sealed payload:
**16 shards**, **7,884,579,122 bytes**. All sixteen destination receipts were
verified by approximately **12:44 UTC**; acknowledged source reclamation then
drained the sealed-source backlog. Standard-reader coordinate and cumulative
coverage audits passed by **12:45 UTC**: every payload checksum, **20,000,000**
attempt joins, offsets, finite float32 coordinates and **636,014,400 coordinate
atom rows** were checked for job 44. Native snapshot/reclaim semantics are retained
honestly in its source validation.

Jobs **0–44 are fully durable/audited**: **1,349,123 structures**, **857,404,150
attempts**, **850,448,239 accepted geometries**, **6,955,911 recorded failures**,
**22,338,665,529 coordinate atom rows**, **560 shards** and **280,101,725,058
bytes**. Evidence is `job-0044-generation_gate.json`,
`job-0044-source_validation.json`, `job-0044-coordinate_audit.json`,
`jobs-0000-0044-completion_audit.json` and
`jobs-0000-0044-production_checkpoint.json`. The remaining **414,806 structures**
have **414,806,000 scheduled attempts**.

Original **10615_45**, numeric allocation **11667**, started at **12:42:21 UTC**
on `b200-8d`. Jobs 46–65 remain queued under the existing **%1** throttle. The
job-45 eager source watcher, read-only monitor and eight-stream/64-GB-floor pull
loop remain active. Shared destination headroom remains approximately **12.9
TiB**, not reserved. No recovery, resubmission, native checkout/interpreter change,
scientific-setting/index/budget change, unapproved payload storage or unrelated
cleanup was needed.

### Job 45 durably verified; original job 46 started

Original **10615_45** completed at **13:44:42 UTC on 2026-12-02** in **3,741
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,850,279 accepted geometries**, **141,213 graph
mismatches**, **8,507 parse errors**, **one no-span failure**, minimum free VRAM
**25.6337%**. The eager source audit validated exact coverage and all **16 shards**,
**8,016,901,486 bytes**, before possible verified reclamation. All destination
receipts, standard-reader checksum/finite-float32/offset checks, **20,000,000
attempt joins**, **645,266,049 coordinate atom rows**, and cumulative 0–45 coverage
passed by **13:49 UTC**. Source-reclaim snapshot semantics remain explicit.

Jobs **0–45 are fully durable/audited**: **1,369,123 structures**, **877,404,150
attempts**, **870,298,518 accepted geometries**, **7,105,632 recorded failures**,
**22,983,931,578 coordinate atom rows**, **576 shards**, **288,118,626,544 bytes**.
Evidence: `job-0045-generation_gate.json`, `job-0045-source_validation.json`,
`job-0045-coordinate_audit.json`, `jobs-0000-0045-completion_audit.json`,
`jobs-0000-0045-production_checkpoint.json`. **394,806 structures /394,806,000
scheduled attempts** remain beyond this checkpoint.

Original **10615_46**, numeric **11668**, started at **13:45:12 UTC** on `b200-8d`;
47–65 remain queued under **%1** concurrency. Its eager source watcher, monitor and
eight-stream/64-GB-floor pull loop are active. The sealed-source backlog is zero;
shared Weka headroom is approximately **12.8 TiB**, not reserved. A read-only check
again confirmed clean native checkout `64c7a1e4` and qualified interpreter SHA256
`e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f`.
No recovery, resubmission, retuning, extra GPU attempts, scientific/index/budget
change, unapproved storage or unrelated cleanup was performed.

### Job 46 durably verified; original job 47 started

Original **10615_46** completed at **14:46:36 UTC on 2026-12-02** in **3,684
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,909,427 accepted geometries**, **84,101 graph
mismatches**, **6,472 parse errors**, minimum free VRAM **28.7161%**. The eager
source watcher validated exact coverage and all **16 shards**, **8,131,115,355
bytes**, before possible verified reclamation. All receipts, standard-reader
checksum/finite-float32/offset checks, **20,000,000 attempt joins**, **657,011,091
coordinate atom rows**, and cumulative 0–46 coverage passed by **14:53 UTC**.
Source-reclaim snapshot semantics remain explicit; no model-output top-ups occurred.

Jobs **0–46 are fully durable/audited**: **1,389,123 structures**, **897,404,150
attempts**, **890,207,945 accepted geometries**, **7,196,205 recorded failures**,
**23,640,942,669 coordinate atom rows**, **592 shards**, **296,249,741,899 bytes**.
Evidence: `job-0046-generation_gate.json`, `job-0046-source_validation.json`,
`job-0046-coordinate_audit.json`, `jobs-0000-0046-completion_audit.json`,
`jobs-0000-0046-production_checkpoint.json`. **374,806 structures /374,806,000
scheduled attempts** remain beyond this checkpoint.

Original **10615_47**, numeric **11669**, started at **14:47:05 UTC** on `b200-8d`;
all eight workers subsequently reported generation progress without errors. Jobs
48–65 remain queued under **%1** concurrency. Its eager source watcher, read-only
monitor and eight-stream/64-GB-floor pull loop remain active. The sealed-source
backlog is zero; shared Weka headroom is approximately **12.7 TiB**, not reserved.
No recovery, resubmission, native environment change, retuning, scientific/index/
budget change, unapproved storage or unrelated cleanup was performed.

### Job 47 durably verified; original job 48 started

Original **10615_47** completed at **15:51:25 UTC on 2026-12-02** in **3,860
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,859,549 accepted geometries**, **131,221 graph
mismatches**, **9,230 parse errors**, minimum free VRAM **25.9642%**. The eager
source watcher validated exact coverage and all **16 shards**, **8,141,912,335
bytes**, before possible verified reclamation. All receipts, standard-reader
checksum/finite-float32/offset checks, **20,000,000 attempt joins**, **655,365,117
coordinate atom rows**, and cumulative 0–47 coverage passed by **15:55 UTC**.
Source-reclaim snapshot semantics remain explicit; no model-output top-ups occurred.

Jobs **0–47 are fully durable/audited**: **1,409,123 structures**, **917,404,150
attempts**, **910,067,494 accepted geometries**, **7,336,656 recorded failures**,
**24,296,307,786 coordinate atom rows**, **608 shards**, **304,391,654,234 bytes**.
Evidence: `job-0047-generation_gate.json`, `job-0047-source_validation.json`,
`job-0047-coordinate_audit.json`, `jobs-0000-0047-completion_audit.json`,
`jobs-0000-0047-production_checkpoint.json`. **354,806 structures /354,806,000
scheduled attempts** remain beyond this checkpoint.

Original **10615_48**, numeric **11670**, started at **15:51:54 UTC** on `b200-8d`;
49–65 remain queued under **%1** concurrency. Its eager source watcher, read-only
monitor and eight-stream/64-GB-floor pull loop remain active. The sealed-source
backlog is zero; shared Weka headroom is approximately **12.6 TiB**, not reserved.
No recovery, resubmission, native environment change, retuning, scientific/index/
budget change, unapproved payload storage or unrelated cleanup was performed.

### Job 48 durably verified; original job 49 started

Original **10615_48** completed at **16:54:53 UTC on 2026-12-02** in **3,779
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,897,045 accepted geometries**, **95,014 graph
mismatches**, **7,941 parse errors**, minimum free VRAM **22.8381%**. The eager
source watcher validated exact coverage and all **16 shards**, **8,339,523,821
bytes**, before possible verified reclamation. All receipts, standard-reader
checksum/finite-float32/offset checks, **20,000,000 attempt joins**, **673,522,928
coordinate atom rows**, and cumulative 0–48 coverage passed by **17:00 UTC**.
Source-reclaim snapshot semantics remain explicit; no model-output top-ups occurred.

Jobs **0–48 are fully durable/audited**: **1,429,123 structures**, **937,404,150
attempts**, **929,964,539 accepted geometries**, **7,439,611 recorded failures**,
**24,969,830,714 coordinate atom rows**, **624 shards**, **312,731,178,055 bytes**.
Evidence: `job-0048-generation_gate.json`, `job-0048-source_validation.json`,
`job-0048-coordinate_audit.json`, `jobs-0000-0048-completion_audit.json`,
`jobs-0000-0048-production_checkpoint.json`. **334,806 structures /334,806,000
scheduled attempts** remain beyond this checkpoint.

Original **10615_49**, numeric **11671**, started at **16:55:21 UTC** on `b200-8d`;
50–65 remain queued under **%1** concurrency. Its eager source watcher, read-only
monitor and eight-stream/64-GB-floor pull loop remain active. The sealed-source
backlog is zero; shared Weka headroom is approximately **12.6 TiB**, not reserved.
A read-only recheck confirmed clean native checkout `64c7a1e4` and the unchanged
qualified interpreter link/checksum. No recovery, resubmission, native environment
change, retuning, scientific/index/budget change, unapproved payload storage or
unrelated cleanup was performed.

### Job 49 durably verified; original job 50 started

Original **10615_49** completed at **17:59:44 UTC on 2026-12-02** in **3,863
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,903,876 accepted geometries**, **87,299 graph
mismatches**, **8,824 parse errors**, **one no-span failure**, minimum free VRAM
**27.1313%**. The eager source watcher validated exact coverage and all **16
shards**, **8,374,556,683 bytes**, before possible verified reclamation. All
receipts, standard-reader checksum/finite-float32/offset checks, **20,000,000
attempt joins**, **676,731,784 coordinate atom rows**, and cumulative 0–49 coverage
passed by **18:06 UTC**. Source-reclaim snapshot semantics remain explicit; no
model-output top-ups occurred.

Jobs **0–49 are fully durable/audited**: **1,449,123 structures**, **957,404,150
attempts**, **949,868,415 accepted geometries**, **7,535,735 recorded failures**,
**25,646,562,498 coordinate atom rows**, **640 shards**, **321,105,734,738 bytes**.
Evidence: `job-0049-generation_gate.json`, `job-0049-source_validation.json`,
`job-0049-coordinate_audit.json`, `jobs-0000-0049-completion_audit.json`,
`jobs-0000-0049-production_checkpoint.json`. **314,806 structures /314,806,000
scheduled attempts** remain beyond this checkpoint.

Original **10615_50**, numeric **11672**, started at **17:59:57 UTC** on `b200-8d`;
all eight workers subsequently reported generation progress without errors. Jobs
51–65 remain queued under **%1** concurrency. Its eager source watcher, read-only
monitor and eight-stream/64-GB-floor pull loop remain active. The sealed-source
backlog is zero; shared Weka headroom is approximately **12.5 TiB**, not reserved.
No recovery, resubmission, native environment change, retuning, scientific/index/
budget change, unapproved payload storage or unrelated cleanup was performed.

### Job 50 durably verified; original job 51 started

Original **10615_50** completed at **19:05:55 UTC on 2026-12-02** in **3,958
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,862,359 accepted geometries**, **127,183 graph
mismatches**, **10,457 parse errors**, **one no-span failure**, minimum free VRAM
**24.2800%**. The eager source watcher validated exact coverage and all **16
shards**, **8,480,632,394 bytes**, before possible verified reclamation. All
receipts, standard-reader checksum/finite-float32/offset checks, **20,000,000
attempt joins**, **683,312,219 coordinate atom rows**, and cumulative 0–50 coverage
passed by **19:10 UTC**. Source-reclaim snapshot semantics remain explicit; no
model-output top-ups occurred.

Jobs **0–50 are fully durable/audited**: **1,469,123 structures**, **977,404,150
attempts**, **969,730,774 accepted geometries**, **7,673,376 recorded failures**,
**26,329,874,717 coordinate atom rows**, **656 shards**, **329,586,367,132 bytes**.
Evidence: `job-0050-generation_gate.json`, `job-0050-source_validation.json`,
`job-0050-coordinate_audit.json`, `jobs-0000-0050-completion_audit.json`,
`jobs-0000-0050-production_checkpoint.json`. **294,806 structures /294,806,000
scheduled attempts** remain beyond this checkpoint.

Original **10615_51**, numeric **11673**, started at **19:06:21 UTC** on `b200-8d`;
52–65 remain queued under **%1** concurrency. Its eager source watcher, read-only
monitor and eight-stream/64-GB-floor pull loop remain active. The sealed-source
backlog is zero; shared Weka headroom is approximately **12.4 TiB**, not reserved.
No recovery, resubmission, native environment change, retuning, scientific/index/
budget change, unapproved payload storage or unrelated cleanup was performed.

### Job 51 durably verified; original job 52 placed on b200-8c

Original **10615_51** completed at **20:11:20 UTC on 2026-12-02** in **3,899
seconds**; main, batch and worker step all exited `COMPLETED/0:0`. Eight distinct
GPU workers passed the frozen generation gates: **20,000 structures**,
**20,000,000 attempts**, **19,912,529 accepted geometries**, **79,818 graph
mismatches**, **7,653 parse errors**, minimum free VRAM **27.5578%**. The eager
source watcher validated exact coverage and all **16 shards**, **8,616,154,291
bytes**, before possible verified reclamation. Transfers remained progressing
despite variable throughput; the exact receipt set, standard-reader checksum/
finite-float32/offset checks, **20,000,000 attempt joins**, **696,938,515 coordinate
atom rows**, and cumulative 0–51 coverage passed by **20:19 UTC**. Source-reclaim
snapshot semantics remain explicit; no model-output top-ups occurred.

Jobs **0–51 are fully durable/audited**: **1,489,123 structures**, **997,404,150
attempts**, **989,643,303 accepted geometries**, **7,760,847 recorded failures**,
**27,026,813,232 coordinate atom rows**, **672 shards**, **338,202,521,423 bytes**.
Evidence: `job-0051-generation_gate.json`, `job-0051-source_validation.json`,
`job-0051-coordinate_audit.json`, `jobs-0000-0051-completion_audit.json`,
`jobs-0000-0051-production_checkpoint.json`. **274,806 structures /274,806,000
scheduled attempts** remain beyond this checkpoint.

The scheduler placed original **10615_52**, numeric **11674**, on **`b200-8c`**
starting **20:11:21 UTC**, under the existing **%1** throttle. The original job has
no fixed-node request; no node was activated or allocation added by this operator.
Direct compute-node SSH was denied, so two short read-only Slurm steps inside the
existing allocation checked GPU metadata and standard-library environment/source/
config fingerprints. The node has **eight distinct B200s, 183,359 MiB each, driver
580.178.04**, matching the preceding node's model/memory/driver. Actual compute
Python is the qualified August build with interpreter SHA256 `e50d468e…bb150f`;
native source is clean `64c7a1e4`, and resolved config SHA256 remains `139c69ba…fbad3`.
These checks imported no model, made **zero extra GPU generation attempts**, and
changed no environment, authentication or scientific setting. They are **not a new
bitwise numerical-replay qualification**. Evidence is
`job-0052-node_change_observation.json`; all eight production workers subsequently
reported generation progress without errors.

Jobs 53–65 remain queued. The job-52 eager source watcher, monitor and
eight-stream/64-GB-floor pull loop are active. The sealed-source backlog is zero;
shared Weka headroom is approximately **12.2 TiB**, not reserved. No recovery,
resubmission, retuning, unapproved storage or unrelated cleanup was required.

### Job 52 generation passed; transient throttle change and cleanup races

Original **10615_52** on `b200-8c` completed at **21:19:43 UTC on 2026-12-02** in
**4,102 seconds**. Main, batch and generation step all exited `COMPLETED/0:0`;
the two earlier read-only diagnostic steps also exited `0:0`. All eight distinct
GPU workers passed frozen generation gates: **20,000 structures**, **20,000,000
attempts**, **19,862,141 accepted geometries**, **126,436 graph mismatches**,
**11,423 parse errors**, minimum free VRAM **24.7414%**. Native eager validation
passed exact coverage and all **16 shards**, **8,687,298,771 bytes**, before possible
verified reclamation. Evidence: `job-0052-generation_gate.json` and
`job-0052-source_validation.json`. No generation retry or model-output top-up occurred.

At **21:14:43 UTC**, the monitor detected a second allocation: original
**10615_53**, numeric **11675**, started at **21:14:17 UTC** on `b200-8d` while 52
was active. Read-only `scontrol` confirmed **ArrayTaskThrottle=2** on both tasks;
this operator had not requested that increase, and its actor/cause is not
established. The future-start throttle was restored to **1**. Both healthy jobs
were retained rather than cancelling completed work; they use distinct immutable
campaign CSVs and budgets. The observed overlap lasted **326 seconds**, ending
with job 52 at **21:19:43 UTC**; there was then only one eight-GPU allocation. No
new submission or cancellation was made. The user was asked whether the increase
to 16 GPUs was intentional; no answer had been received at this checkpoint.
Evidence: `job-0053-concurrency_change_observation.json`.

The frozen launcher runs one receipt-backed reclaim loop per allocation, every
30 seconds. Inspection found no lock around validate/rename/delete of shared-spool
shards. Job 52's cleanup loop reported a checksum-read failure for
`shard_j0052_r00_00000/coordinates.zarr/948.0` and a missing chunk for
`shard_j0052_r05_00000/coordinates.zarr/107.0`. Concurrent source reclamation is
consistent with these symptoms; the exact checksum-read failure mechanism is not
independently established. Both corresponding destination shards passed **full
payload validation**, manifest/receipt matching and exact reported-chunk SHA256
checks. No destination corruption was found in those targeted checks. Full job-52
destination auditing remains pending; **a cleanup traceback is not a reason to
resample or discard completed attempts**. Evidence is
`job-0052-cleanup_race_observation.json`. Source code, environment, science settings
and checksum safeguards remain unchanged; keep future generation serialized.

Generation through job 52 covers **1,509,123 structures**, **1,017,404,150
attempts**, **1,009,505,444 accepted geometries**, **7,898,706 recorded failures**,
**688 shards**, **346,889,820,194 bytes**. Jobs **0–51 remain fully durable**.
Original job 53 is healthy with all eight workers progressing. Its eager source
watcher, main monitor and eight-stream/64-GB-floor pull loop are active. Native
buffers and the approximately **12.1-TiB shared destination headroom** are ample;
no unapproved payload destination or unrelated cleanup was used.

### Job 52 fully durable; full destination audit resolves data-integrity concern

By **21:36 UTC on 2026-12-02**, all **16 job-52 destination shards**,
**8,687,298,771 bytes**, had verified receipts, and source acknowledgement/reclaim
had drained the sealed backlog. Its standard-reader audit passed **every payload
checksum**, **20,000,000 attempt joins**, offsets, ensemble coverage, finite
float32 coordinates and **700,178,779 coordinate atom rows**. Cumulative 0–52
coverage also passed. The earlier targeted proof for the two chunks named in
cleanup tracebacks is now backed by full-job validation. **No destination data loss
was found; no ligand or GPU generation attempt was repeated.** The transient
shared-reclaim race remains an operational concern for parallel allocations, not
a demonstrated loss of generated molecular data. The exact checksum-read symptom
mechanism remains unproven; no checksum safeguard was relaxed.

Jobs **0–52 are fully durable/audited**: **1,509,123 structures**, **1,017,404,150
attempts**, **1,009,505,444 accepted geometries**, **7,898,706 recorded failures**,
**27,726,992,011 coordinate atom rows**, **688 shards**, **346,889,820,194 bytes**.
Evidence is `job-0052-coordinate_audit.json`, `jobs-0000-0052-completion_audit.json`,
`jobs-0000-0052-production_checkpoint.json` and `job-0052-cleanup_resolution.json`.
Earlier pending generation/source/cleanup observations were not rewritten to
pretend destination verification had already happened. **254,806 structures /
254,806,000 scheduled attempts** remain beyond this checkpoint.

Only original **10615_53** is active on eight GPUs on `b200-8d`, with all workers
progressing without errors. Jobs 54–65 remain queued under the restored **%1**
throttle. The question about whether 16 GPUs were intended is unanswered; no
further expansion was authorized by this operator. Native code/environment,
index, seeds, budgets and scientific settings remain frozen. The source watcher,
read-only monitor and eight-stream/64-GB-floor pull loop continue, with ample
native buffers and approximately **12.1 TiB** shared destination headroom.

### Job 53 fully durable; second external throttle change and source retention

Original **10615_53** completed at **22:20:58 UTC on 2026-12-02** in **4,001
seconds**, main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU workers
passed frozen gates: **20,000 structures**, **20,000,000 attempts**, **19,909,412
accepted geometries**, **82,032 graph mismatches**, **8,556 parse errors**, minimum
free VRAM **27.4781%**. No inference failure or model-output top-up occurred.

Its eager native watcher reported an incomplete snapshot inventory for
`shard_j0053_r01_00001`, which had already been receipt-backed and reclaimed. This
auxiliary audit was **not relabelled as a complete native payload audit**. A separate
read-only reconciliation checked all **16 native returned receipts and reclaim
tombstones**, their exact frozen ligand/rank assignment, native/local receipt
manifest hashes and **8,854,284,591 bytes**. Full destination standard-reader checks
passed every payload checksum, **20,000,000 attempt joins**, offsets, finite float32
values and **716,738,832 coordinate atom rows**. Cumulative 0–53 coverage passed by
**22:34 UTC**. Evidence: `job-0053-generation_gate.json`,
`job-0053-source_validation.json`, `job-0053-coordinate_audit.json`,
`jobs-0000-0053-completion_audit.json`, `jobs-0000-0053-production_checkpoint.json`.
No missing geometry was regenerated to compensate for source reclamation.

Jobs **0–53 are fully durable/audited**: **1,529,123 structures**, **1,037,404,150
attempts**, **1,029,414,856 accepted geometries**, **7,989,294 recorded failures**,
**28,443,730,843 coordinate atom rows**, **704 shards**, **355,744,104,785 bytes**.
**234,806 structures /234,806,000 attempts** remain beyond this checkpoint.

At **22:20:08 UTC**, monitoring detected another overlap: original **10615_54**,
numeric **11676**, had started on `b200-8c` at **22:19:27 UTC** while 53 still ran.
`scontrol` again showed **ArrayTaskThrottle=2**, despite the prior restoration to 1;
the actor is unknown and the GPU-count question remained unanswered. No second
throttle override was made. After 53 exited at **22:20:58 UTC** (a **91-second**
53/54 overlap), existing original **10615_55**, numeric **11677**, started on
`b200-8d` at **22:21:21 UTC**. Both now run eight GPUs each under the externally
set throttle. This operator made **no new GPU submissions, cancellations, numerical
changes or self-authorized resource increase**; read-only health checks and data
auditing continue while the intended GPU total is clarified.

To avoid competing shared-spool cleanup loops, supported source-reclaim stop
markers for allocations **11676 and 11677** were applied at approximately
**22:28 UTC**. They stop only background reclamation, not inference or verified
offload; an in-flight receipt-checked sweep can finish first. Source retention is
feasible: frozen jobs 54–65 contain **121,423,896,000 bytes** of raw coordinates if
every attempt succeeds, or **139,637,480,400 bytes** with a **15% planning allowance**
(not a hard total-payload bound). Native free space was approximately **209 GiB on
fs1 +424 GiB on fs2**. All disk guards remain enabled; any eventual cleanup must
have a single owner after per-job reclaimers quiesce. Fresh jobs remove their own
stop markers on startup, which must be accounted for before further reclamation.
Native source remains pinned to `64c7a1e4`; no scientific code or configuration was
changed. Both jobs 54–55 subsequently showed all eight workers progressing without
errors. The source watchers, observed-fleet monitor and original eight-stream/
64-GB-floor pull loop remain active, with no transfer backlog at this checkpoint.

### Jobs 54–55 fully durable; startup cleanup overlap checked without regeneration

Original **10615_54** completed on `b200-8c` at **23:29:27 UTC on 2026-12-02**,
after **4,200 seconds**. Main, batch and generation step exited `COMPLETED/0:0`.
Eight distinct GPU workers passed frozen gates: **20,000 structures**, **20,000,000
attempts**, **19,860,055 accepted geometries**, **128,817 graph mismatches**,
**11,126 parse errors**, **2 no-span failures**, minimum free VRAM **23.8863%**.
Eager native validation passed all **16 shards /8,967,980,058 bytes**. Full
destination checks passed every payload checksum, all attempt/offset joins, finite
float32 coordinates and **723,251,828 atom rows**; cumulative 0–54 coverage passed.
Evidence: `job-0054-generation_gate.json`, `job-0054-source_validation.json`,
`job-0054-coordinate_audit.json`, `jobs-0000-0054-completion_audit.json`,
`jobs-0000-0054-production_checkpoint.json`.

Original **10615_55** completed on `b200-8d` at **23:31:23 UTC**, after **4,202
seconds**. Main, batch and generation step exited `COMPLETED/0:0`. Eight distinct
GPU workers passed frozen gates: **20,000 structures**, **20,000,000 attempts**,
**19,898,106 accepted geometries**, **91,070 graph mismatches**, **10,823 parse
errors**, **1 no-span failure**, minimum free VRAM **25.5268%**. Its full destination
reader audit passed all **16 shards /9,104,598,851 bytes**, every checksum,
**20,000,000 attempt joins** and **736,229,922 finite float32 coordinate atom rows**.
Cumulative 0–55 coverage passed by **23:36 UTC**. Evidence:
`job-0055-generation_gate.json`, `job-0055-source_validation.json`,
`job-0055-coordinate_audit.json`, `jobs-0000-0055-completion_audit.json`,
`jobs-0000-0055-production_checkpoint.json`.

The job-55 eager source watcher did not retain a snapshot of
`shard_j0055_r01_00001`. Unlike the job-53 native state at reconciliation, a direct
inspection at approximately **23:32 UTC** still found this job-55 native path.
Thus the snapshot miss alone does **not** establish reclamation or data loss. All
16 returned receipts, frozen ligand/rank assignments, remaining native payloads
and reclaim tombstones were reconciled. The source report explicitly preserves
the incomplete eager audit; destination audits provide the complete durability
proof. The exact original watcher-miss mechanism was not independently proven.

A demonstrated auxiliary timing gap was corrected: the original watcher took a
directory snapshot before checking whether all eight completion reports existed.
A shard sealing between those actions could be omitted. The read-only watcher
now rescans once after observing all eight reports. A zero-GPU control-flow
regression reproduced the old miss and passed with the fix. The preserved future
watcher is `operator-controls/eager-source-audit.py`, SHA256
`78dfa3234809189ebd281ded3bc9f2e8a26794fdde43e549c1fd84230ac7b992`, with
`operator-controls/eager-source-audit-rescan-regression.json`. Existing job-56/57
watchers were not replaced. **No native inference code, model, decoder, scientific
setting, index or generated geometry changed.**

Existing originals **10615_56 /11678** and **10615_57 /11679** started at
**23:29:58 UTC** on `b200-8c` and **23:31:53 UTC** on `b200-8d`, respectively.
Supported stop markers were verified at **23:30:21** and **23:32:59 UTC** after
their actual generation steps started. The launcher starts its first reclaim sweep
before a late marker can be applied; an in-flight sweep is not cancelled. Job 57
reported an unsafe/vanished job-54 source target and a job-55 source checksum read;
job 56 reported a missing job-55 source chunk. All three destination shards passed
targeted full-payload validation, receipt/manifest checks, and both named chunks
matched their manifest SHA256 values. Full job-54/55 audits also passed. **No
destination data loss was found and no GPU generation was repeated.** Concurrent
reclamation is consistent with these errors; the exact checksum-read mechanism
remains unproven. Evidence: `jobs-0056-0057-cleanup_resolution.json`. The monitor
acknowledges only exact investigated traceback digests, not arbitrary later errors.

Jobs **0–55 are fully durable/audited**: **1,569,123 structures**, **1,077,404,150
terminal attempts**, **1,069,173,017 accepted geometries**, **8,231,133 retained
model-output failures**, **29,903,212,593 coordinate atom rows**, **736 shards**,
**373,816,683,694 bytes**. **194,806 structures /194,806,000 attempts** remain beyond
this checkpoint. Both jobs 56–57 have all eight workers advancing; 58–65 remain
queued under the externally observed throttle of 2. The GPU-count question remains
unanswered. No new submission, cancellation or further throttle change was made by
this operator. All guards, the native source pin, read-only monitor and the single
eight-stream/64-GB-floor pull loop remain in place. Three already-receipted sealed
source copies remained at 23:40 UTC; this is retained physical data, not an offload
backlog. Shared destination free space remained above **12,000 GiB**.

### Jobs 56–57 fully durable; original jobs 58–59 started

Original **10615_56** on `b200-8c` completed at **00:40:53 UTC on 2026-12-03**,
after **4,255 seconds**. Main, batch and generation step exited `COMPLETED/0:0`.
All eight distinct GPU workers passed frozen gates: **20,000 structures**,
**20,000,000 attempts**, **19,880,364 accepted geometries**, **109,457 graph
mismatches**, **10,179 parse errors**, minimum free VRAM **21.1354%**. The original
eager watcher missed final snapshots `shard_j0056_r02_00001` and
`shard_j0056_r07_00001`; the exact miss mechanism was not independently proven.
Receipt-backed reconciliation retained that incomplete-audit status. Its initial
read of a native source file encountered **ESTALE** while the next allocation's
startup sweep reclaimed verified copies. A later read-only reconciliation passed
all 16 returned receipts, exact frozen ligand/rank assignment, remaining native
payloads and tombstones. **No GPU attempt was repeated.** Full destination checks
passed **16 shards /9,316,256,057 bytes**, every checksum, **20,000,000 attempt
joins** and **752,842,423 finite float32 coordinate atom rows**. Cumulative 0–56
coverage passed. Evidence is the job-0056 generation/source/coordinate reports and
`jobs-0000-0056-production_checkpoint.json`.

Original **10615_57** on `b200-8d` completed at **00:45:16 UTC**, after **4,403
seconds**, main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU workers
passed frozen gates: **20,000 structures**, **20,000,000 attempts**, **19,872,946
accepted geometries**, **114,227 graph mismatches**, **12,827 parse errors**,
minimum free VRAM **22.9493%**. Its original eager watcher passed all **16 native
shards /9,476,730,967 bytes**. Full destination checks passed every payload checksum,
all **20,000,000 attempt joins**, offsets and **765,594,876 finite float32 coordinate
atom rows**; cumulative 0–57 coverage passed by **00:50 UTC**. Evidence is the
job-0057 generation/source/coordinate reports, `jobs-0000-0057-completion_audit.json`
and `jobs-0000-0057-production_checkpoint.json`.

For fallback source reports, the operator checkpoint gate now additionally compares
each native returned receipt's manifest hashes, byte count and ligand count with
the corresponding YSU receipt. All **48 fallback shards** for jobs **53, 55 and 56**
passed this explicit cross-check. This strengthens metadata reconciliation only;
the standard payload/coordinate verifier and native inference code are unchanged.

Existing originals **10615_58 /11680** and **10615_59 /11681** started at
**00:41:21 UTC** on `b200-8c` and **00:45:21 UTC** on `b200-8d`. Supported stop
controls were verified after their actual generation steps started; both use the
preserved final-rescan source watcher. Job 59's first cleanup sweep reported
`Unsafe reclaim target .../shard_j0057_r06_00000`. The target is now absent, with
matching native receipt/tombstone and YSU receipt hashes; its tombstone records
reclamation at approximately **00:45:30 UTC**. Both full native job-57 snapshots
and full destination audits passed. **No destination data loss was found and no
generation was repeated.** Evidence: `job-0059-cleanup_resolution.json`. The exact
traceback digest is acknowledged; any new error still alerts. A late stop marker
still does not provide cross-process mutual exclusion or cancel an in-flight sweep.

Jobs **0–57 are fully durable/audited**: **1,609,123 structures**, **1,117,404,150
attempts**, **1,108,926,327 accepted geometries**, **8,477,823 retained model-output
failures**, **31,421,649,892 coordinate atom rows**, **768 shards**, **392,609,670,718
bytes**. **154,806 structures /154,806,000 attempts** remain beyond this checkpoint.
Jobs 58–59 are active, and 60–65 remain queued under the externally observed
throttle of 2. The GPU-count question remains unanswered; this operator made no
new GPU submission, cancellation or further throttle change. The pinned native
checkout, model, index, seeds, budgets and no-postprocessing contract are unchanged.
The monitor and single eight-stream/64-GB-floor pull loop continue. Sealed source
copies that remain after verified offload are retained copies, not transfer backlog;
all disk guards remain enabled and shared headroom remains ample, not reserved.

### Jobs 58–59 fully durable; frozen input bundle preserved

Original **10615_58** on `b200-8c` completed at **01:56:28 UTC on 2026-12-03** in
**4,507 seconds**, main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU
workers passed frozen gates: **20,000 structures**, **20,000,000 attempts**,
**19,878,000 accepted geometries**, **109,217 graph mismatches**, **12,783 parse
errors**, minimum free VRAM **22.6919%**. The corrected final-rescan watcher passed
all **16 native shards /9,682,773,291 bytes**. Full destination checks passed every
payload checksum, all **20,000,000 attempt joins**, offsets and **782,943,190 finite
float32 coordinate atom rows**; cumulative 0–58 coverage passed.

Original **10615_59** on `b200-8d` completed at **02:02:37 UTC** in **4,636 seconds**,
main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU workers passed
frozen gates: **20,000 structures**, **20,000,000 attempts**, **19,875,461 accepted
geometries**, **110,473 graph mismatches**, **14,066 parse errors**, minimum free
VRAM **22.3036%**. Its corrected watcher passed all **16 native shards
/9,931,450,384 bytes**. Full destination checks passed every checksum, all
**20,000,000 attempt joins**, offsets and **803,134,965 finite float32 coordinate
atom rows**. Cumulative 0–59 coverage passed by **02:13 UTC**. This does not erase
the earlier investigated startup-cleanup warning; it confirms all job-59 outputs
are durable without resampling or changing the inference method.

Evidence is the job-0058/job-0059 generation/source/coordinate reports, their
cumulative completion audits and `jobs-0000-0058-production_checkpoint.json` /
`jobs-0000-0059-production_checkpoint.json`. Jobs **0–59 are fully durable/audited**:
**1,649,123 structures**, **1,157,404,150 terminal attempts**, **1,148,679,788 accepted
geometries**, **8,724,362 retained model-output failures**, **33,007,728,047 coordinate
atom rows**, **800 shards**, **412,223,894,393 bytes**. **114,806 structures /
114,806,000 attempts** remain beyond this checkpoint.

Existing originals **10615_60 /11682** and **10615_61 /11683** started at
**01:56:59 UTC** on `b200-8c` and **02:02:48 UTC** on `b200-8d`, eight GPUs each.
Both have all eight workers reporting progress without new errors. Supported
source-retention controls and corrected source watchers are installed. Jobs 62–65
remain queued under the externally observed throttle of 2; the GPU-count question
is still unanswered. No new submission, cancellation, further throttle change,
scientific adjustment or model-output top-up was made by this operator. By
**02:07 UTC**, receipt-backed cleanup had drained the canonical sealed-source
backlog to zero. The single eight-stream/64-GB-floor pull loop and all disk guards
continue; shared source/destination headroom remains ample, not reserved.

For portable rechecking, the approved YSU run directory now contains exact frozen
input copies under `provenance/`: the Qwen index and original README/checksum
manifest, all 66 campaign CSVs and campaign JSON, and native resolved production
configuration. **71 files /218,731,673 bytes** were checked against original hashes;
the Qwen SMILES still matches `dad7e67a…4f91e`, the campaign `abdd7f7e…90630`, and
the production config `139c69ba…fbad3`. The bundle does **not** claim to contain the
complete master index or every sidecar referenced by its archived full-index
checksum manifest. See `provenance/input_bundle_validation.json`. No original
index/campaign file or generated coordinate was changed. Final full audits will
use the identical `provenance/campaign` mirror, with no `--jobs` restriction.

A read-only native pin check at **02:18 UTC** reconfirmed clean source `64c7a1e4`,
unchanged production config and the qualified private interpreter SHA256
`e50d468e…bb150f`, with zero extra GPU attempts. Evidence is
`provenance/native_pin_after_job0059.json`. No environment or native code repair
was needed in this interval.

### Jobs 60–61 fully durable; only the last four logical jobs remain

Original **10615_60** on `b200-8c` completed at **03:17:16 UTC on 2026-12-03** in
**4,817 seconds**, main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU
workers passed frozen gates: **20,000 structures**, **20,000,000 attempts**,
**19,853,289 accepted geometries**, **129,101 graph mismatches**, **17,610 parse
errors**, minimum free VRAM **21.5368%**. Its corrected native watcher passed all
**16 shards /10,222,870,211 bytes**. Full destination checks passed every checksum,
all **20,000,000 attempt joins**, offsets and **825,566,884 finite float32 coordinate
atom rows**; cumulative 0–60 coverage passed by **03:25 UTC**.

Original **10615_61** on `b200-8d` completed at **03:25:46 UTC** in **4,978 seconds**,
main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU workers passed
frozen gates: **20,000 structures**, **20,000,000 attempts**, **19,831,331 accepted
geometries**, **148,235 graph mismatches**, **20,434 parse errors**, minimum free
VRAM **19.5527%**. Its corrected watcher passed all **16 native shards
/10,597,280,657 bytes**. Full destination checks passed every checksum, all
**20,000,000 attempt joins**, offsets and **854,772,437 finite float32 coordinate
atom rows**. Cumulative 0–61 coverage passed by **03:31 UTC**. No operational
failure, extra model sampling, numerical change or new repair was needed for either
job. All model-output failures remain terminal records with their raw failed tokens.

Evidence is the job-0060/job-0061 generation/source/coordinate reports, cumulative
completion audits and `jobs-0000-0060-production_checkpoint.json` /
`jobs-0000-0061-production_checkpoint.json`. Jobs **0–61 are fully durable/audited**:
**1,689,123 structures**, **1,197,404,150 terminal attempts**, **1,188,364,408 accepted
geometries**, **9,039,742 retained model-output failures**, **34,688,067,368 coordinate
atom rows**, **832 shards**, **433,044,045,261 bytes**. **74,806 structures /
74,806,000 attempts** remain beyond this checkpoint.

Existing originals **10615_62 /11684** and **10615_63 /11685** started at
**03:17:21 UTC** on `b200-8c` and **03:25:51 UTC** on `b200-8d`, eight GPUs each.
Both have all eight workers reporting progress without new errors. Their supported
stop markers and corrected source watchers are installed; only originals **64–65**
remain queued. The externally observed throttle remains 2 and the GPU-count
question remains unanswered. No new submission, cancellation or further throttle
change was made by this operator. Native source/config, index, model, decoder,
seeds, budgets and no-postprocessing settings remain frozen.

The single eight-stream/64-GB-floor pull loop and all disk guards remain active.
Some receipt-backed source copies are retained until a later safe sweep; they are
not missing destination data. Source/destination free space remains ample and
shared, not reserved. The exact frozen input mirror remains available under YSU
`provenance/` for final unrestricted full-campaign audits. The shorter job-65 tail
may finish out of order: its selected coordinate audit can pass first, but a full
0–65 checkpoint must wait for job 64. Do not repeat generated attempts to force
completion order or top up model-output failures.

### Jobs 62–63 fully durable; final two original tasks running

Original **10615_62** on `b200-8c` completed at **04:44:57 UTC on 2026-12-03** in
**5,256 seconds**, main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU
workers passed the frozen gates: **20,000 structures**, **20,000,000 attempts**,
**19,786,057 accepted geometries**, **191,644 graph mismatches**, **22,297 parse
errors**, **2 no-span failures**, minimum free VRAM **20.0381%**. Its corrected
native watcher passed all **16 shards /11,067,723,581 bytes**. Full destination
checks passed every payload checksum, all **20,000,000 attempt joins**, offsets and
**890,508,109 finite float32 coordinate atom rows**. Cumulative 0–62 coverage passed
by **04:50 UTC**.

Original **10615_63** on `b200-8d` completed at **05:00:21 UTC** in **5,670 seconds**,
main/batch/generation step all `COMPLETED/0:0`. Eight distinct GPU workers passed
the frozen gates: **20,000 structures**, **20,000,000 attempts**, **19,699,428 accepted
geometries**, **271,923 graph mismatches**, **28,649 parse errors**, minimum free
VRAM **14.9595%**. Its corrected watcher passed all **16 native shards
/11,799,183,396 bytes**. Full destination checks passed every checksum, all
**20,000,000 attempt joins**, offsets and **944,303,570 finite float32 coordinate
atom rows**. Cumulative 0–63 coverage passed by **05:06 UTC**. Neither job required
an infrastructure repair, new sampling or a numerical/configuration change.
Model-output failures remain terminal records, with their raw failed tokens retained.

Evidence is the job-0062/job-0063 generation/source/coordinate reports, cumulative
completion audits and `jobs-0000-0062-production_checkpoint.json` /
`jobs-0000-0063-production_checkpoint.json`. Jobs **0–63 are fully durable/audited**:
**1,729,123 structures**, **1,237,404,150 terminal attempts**, **1,227,849,893 accepted
geometries**, **9,554,257 retained model-output failures**, **36,522,879,047 coordinate
atom rows**, **864 shards**, **455,910,952,238 bytes**. Exactly **34,806 structures /
34,806,000 attempts** remain beyond this checkpoint.

The final existing originals **10615_64 /11686** and **10615_65 /10615** started at
**04:45:21 UTC** on `b200-8c` and **05:00:51 UTC** on `b200-8d`, eight GPUs each.
The last task's actual numeric allocation is **10615**; it is not the next sequential
ID after 11686. Both now have all eight workers reporting progress without new
errors. Their supported source-retention controls and corrected source watchers
are installed. **No production task remains queued.** No new GPU submission,
cancellation or further scheduler-throttle change was made by this operator; the
external concurrency setting is still not treated as user approval to expand it.

The single eight-stream/64-GB-floor pull loop and all disk guards remain active.
Transfers are caught up with sealed output at this checkpoint. Some receipted source
copies remain intentionally retained; no manual competing reclaimer was started.
Final unrestricted completion and coordinate audits, using the identical frozen
`provenance/campaign` input mirror and omitting `--jobs`, are still required after
both remaining jobs finish. A shorter job-65 tail completing first must not be
mistaken for missing job-64 data or trigger repeated generation.

### Job 65 scheduler-preemption failure; preserved prefix and local fix

Original **10615_65 /10615** failed at **06:14:21 UTC on 2026-12-03**, after
**4,410 seconds**, exit `15:0`. Its generation step was cancelled after worker
ranks 3 and 6 raised `EngineDeadError`; both engine traces identify the actual
cause: `FinalOnlyAsyncScheduler._update_request_with_output` raised
`Unexpected stale output in the non-resumable pilot`. Job 64 remained healthy.

Inspection of the exact pinned vLLM scheduler shows that ordinary KV-cache
preemption marks in-flight output stale, even for non-resumable requests. Native
handling deliberately appends these valid tokens and applies stopping, but does
not mutate reset computed-token/placeholder counters. Drop-mode stale output is
already discarded by the native caller before this helper. The custom V22 guard
incorrectly rejected the remaining supported case. No evidence of an OOM was found.

The job's **8 sealed shards /9,552 molecules /9,552,000 attempts** are verified on
YSU (**7,159,577,625 bytes**) and are not being repeated. The remaining **5,254
molecules** lack a durable shard. The last stdout counters total **10,920 buffered
molecules**, not 10,920 durably saved molecules: ShardWriter accumulates complete
ligands in RAM between atomic shard seals. Thus at least **1,368 logged buffered
molecules**, plus any unlogged in-flight work, need recomputation after this actual
process failure. This is infrastructure recovery, not topping up terminal model
failures. The original stdout/stderr are preserved under
`recovery-job0065-20261203/original-logs/`; no original COMPLETE reports existed.

A minimal local fix removes only the stale-output rejection and forwards the flag
to the unchanged native helper. Two regression cases first failed against the old
guard and now pass: preemption output on an intermediate step and on a stopping
step preserve native token history, reset-counter behavior and one final delivery.
All **79 focused scheduler/final-generation tests pass**; the full suite reports
**538 passed, 1 skipped and the same 2 pre-existing missing-dashboard-asset/table
failures**. The test-created empty SQLite file was removed, leaving user data intact.

The native production checkout, original staged V22 files and configuration remain
unchanged while job 64 runs. GPU qualification and a provenance-recorded recovery
entrypoint are still pending; no retry or new GPU allocation has been submitted.
Recovery must skip the existing 9,552 verified molecules, retain exact budgets and
seeds, and aggregate prior shards with new completion reports rather than applying
the fresh-run-only gate to resumed work. Wait for job 64 to finish before recovery
GPU work; do not treat the external throttle as consent to increase concurrency.

The recovery entrypoint and its guards now pass **83 focused tests**. The final
full-suite check reports **542 passed, 1 skipped and the same 2 existing dashboard
asset/table failures**. The recovery allocation will first compare 16 selected
heavy/failure-neighborhood ligands, 1,000 attempts each, between the native async
scheduler and the fixed final-only scheduler. This is **32,000 additional
qualification attempts**, kept outside the canonical dataset. Both scheduler paths
must actually encounter stale preemption output and match all tokens, seeds,
statuses and accepted coordinate bits before production can resume.

The implementation leaves the original staged V22 files and their manifest, the
original production worker, deployment and resolved config unchanged. A separate
checksummed module is loaded only in each recovery process (fork children inherit
the explicit module binding). Its exact patch commit, module/config/qualification
hashes and successful completion report are recorded per rank in
`SCHEDULER_RECOVERY.json`. Thus the original base provenance is preserved without
claiming recovered shards used an unpatched runtime. The recovery launcher has no
background source reclaimer. GPU qualification/retry has not yet been submitted.

### Job 64 fully durable; stable receipt contracts for recovery staging

Original **10615_64 /11686** completed at **06:35:09 UTC on 2026-12-03** in
**6,588 seconds**, main/batch/generation step all `COMPLETED/0:0`. Eight workers
passed: **20,000 molecules**, **20,000,000 attempts**, **19,411,138 accepted
geometries**, **546,357 graph mismatches**, **42,504 parse errors**, **1 no-span
failure**, minimum free VRAM **13.4030%**. All **16 native shards /13,063,878,607
bytes** passed checksums. Destination checks passed every payload checksum,
all **20,000,000 attempt joins**, and **1,024,079,524 finite float32 atom rows**.
Cumulative 0–64 coverage passed by **06:40 UTC**.

Jobs **0–64 are fully durable/audited**: **1,749,123 molecules**,
**1,257,404,150 terminal attempts**, **1,247,261,031 accepted geometries**,
**10,143,119 retained model-output failures**, **37,546,958,571 coordinate atom
rows**, **880 shards**, **468,974,830,845 bytes**. The failed job-65 prefix adds
9,552 already-saved molecules outside that contiguous checkpoint; only 5,254
molecules lack durable generation. No original allocation is still generating.

Recovery code, the explicit fixed scheduler module and a manifest were staged in a
new native `final-generation/recovery/job0065-preemption-20261203/` directory, without
changing the native base checkout or original staged runtime. Read-only full hashes
reconfirmed the pinned model, decoder, qualified interpreter and original scheduler.
The first zero-GPU staging guard correctly rejected a whole-file receipt hash that
had changed: the pull loop revalidates intentionally retained source shards and
refreshes `verified_at_unix`. It was not a payload or ligand-inventory change.

The recovery manifest now distinguishes immutable code/config hashes from stable
receipt contracts. Those contract hashes exclude **only** `verified_at_unix` and
retain every other field, including full ligand IDs, byte count and payload hashes.
A regression allows timestamp refreshes but rejects ID/payload changes. **84 focused
tests pass**; the final full suite reports **543 passed, 1 skipped and the same
2 pre-existing dashboard asset/table failures**. No GPU qualification/retry has yet
been submitted; staging is being rechecked under the corrected metadata contract.

### First recovery qualification setup rejected; no new generation

After zero-GPU preflight passed **12 immutable files and 8 stable receipt
contracts**, a single eight-B200 recovery allocation **11704_65 /11704** started on
`b200-8c` at **06:45:05 UTC**. It did not overlap job 64. The original partial job-65
failure remained explicitly tracked, not reclassified as a startup failure.

The native qualification phase failed at **06:48:24 UTC**, after **199 seconds**,
before `LLM(...)` construction. `models.VLLM` explicitly requires the frozen import
name `final_only_scheduler.FinalOnlyAsyncScheduler` for backend-final-only mode;
the qualification harness had instead supplied its probe class's qualified name.
Thus there were **zero new Qwen attempts**, no COMPLETE reports or qualification
NPZ outputs, and no canonical data changes. The allocated **0.442222 GPU-hours**
are setup overhead. Its exact native staging tree and logs are preserved under
YSU `recovery-job0065-20261203/attempt-11704/`.

The harness now preserves the original config/import name and binds the concrete
native or fixed probe implementation in each fresh qualification process, recording
that actual class in the completion report. Production's explicit fixed overlay
remains separate. Binding tests cover both modes; **86 focused tests pass**, and
the full suite reports **545 passed, 1 skipped and the same 2 pre-existing dashboard
failures**. No frozen model, index, config, original staged source or native base
checkout was changed. The next attempt must use a new versioned staging directory
and pass a CPU evaluation of the actual installed constructor guard before GPU
submission. Prior attempt files must not be overwritten.

### Native-control VRAM failure; isolate a one-ligand retry for the extreme tail

The corrected harness passed zero-GPU verification of all **32 original staged
Python files**, immutable config/code and eight preserved receipt contracts, and
evaluation of the actual installed constructor guard. Single eight-B200 allocation
**11705_65 /11705** then ran on `b200-8c`, **06:55:09–07:00:31 UTC**, **322 seconds**.
Its native-control phase exercised stale preemption output, but rank 4 crossed
the unchanged **5% free-VRAM floor**. The CUDA allocator logged a retry for
**1,203,765,248 bytes** with only **129,630,208 bytes free** on a 191,502,876,672-byte
device. The native control could finish two ligand payloads on rank 4 after that
allocation retry, but the qualification correctly failed its memory gate. The
fixed phase and canonical resume never ran.

Exactly **four 1,000-attempt native-control ligand payloads** were saved with
receipts (ranks 4 and 5); other in-flight native attempts were killed. Do not claim
zero generation for this allocation, or that all 16,000 native requests completed.
The full failed staging tree, payloads and logs are preserved under
`recovery-job0065-20261203/attempt-11705/`. Its **0.715556 allocated GPU-hours** are
qualification cost, not canonical dataset work. No existing canonical conformer
or terminal model-output failure was removed or repeated.

For this failed extreme tail only, recovery now caps groups at **one ligand /
1,000 requests**, while still making every required 1,000 attempts per molecule.
This is an explicit runtime grouping change, not a change to the index, molecular
budget, per-attempt seed, model, sampler settings, FSQ decoder or geometries. The
original worker and deployment/config files remain intact; an isolated loaded
worker module gets the manifest-controlled cap, which it reports as actual group
size. Per-rank recovery sidecars also record the cap.

Both comparison modes use those same groups, generation/decode overlap and the
full remaining per-rank decoder warmup, not just two small test topologies. The
VRAM floor remains **5%**. Safer grouping can avoid natural GPU preemption: rather
than forcing memory pressure again, a zero-GPU proof compiled the **actual pinned
native and fixed helper bodies** and passed intermediate-stale, stopping-stale,
multi-token stop-trimming and ordinary cases. It uses a deterministic history-length
stop stub and makes no claim to be a full scheduler/GPU integration replay. See
`operator-controls/cpu-native-stale-forwarding-proof.py` and
`recovery-job0065-20261203/cpu-stale-forwarding-proof.json`. GPU stale observation
remains reported separately. Token/seed/status/accepted-coordinate-bit equality
and both GPU memory gates are still required before canonical resume.

The updated entrypoint passes **87 focused tests**; the full suite reports
**546 passed, 1 skipped and the same 2 pre-existing dashboard failures**. The next
staging/allocation has not yet been submitted. Neither failed qualification
allocation overlapped another campaign GPU allocation.

### One-ligand eight-GPU recovery qualified; canonical resume started

Versioned staging `job0065-preemption-20261203-v4` passed zero-GPU verification of
**14 immutable files**, **8 stable prefix-receipt contracts**, all **32 original
staged Python files**, the actual installed constructor guard, and the actual base
worker's one-ligand group cap. Four actual-helper CPU cases passed. The source
config, original worker and model/decoder files remain unchanged. See
`recovery-job0065-20261203/native-recovery-preflight-v4.json` and the immutable
`recovery-manifest-v4.json` (SHA256 `a9e5f116d54f086a9fdfb5abb27e4414537842df6d21b9c8122521ee5f436d75`).

Single eight-B200 allocation **11716_65 /11716** started at **07:17:41 UTC** on
`b200-8c`, with no other campaign GPU allocation running. Native comparison step
`.0` passed **07:17:44–07:23:34 UTC** (350 seconds); fixed step `.1` passed
**07:23:34–07:29:10 UTC** (336 seconds), all `COMPLETED/0:0`.

Both modes completed **16 ligands /16,000 attempts** using one-ligand groups,
generation/decode overlap, and full remaining decoder warmup (**656–661 topologies
per worker**, including the selected comparison molecules). The native and fixed
token sequences, attempt seeds and statuses matched exactly on all **16,000 paired
attempts**; all **10,933 accepted coordinate arrays** matched bitwise. Both modes'
minimum free VRAM was **22.4366543%**, above the unchanged 5% guard. Neither mode
needed natural GPU preemption under the smaller groups; the separate actual-helper
CPU proof covers stale forwarding, with its stop-stub scope stated explicitly.
This is not a full-million-attempt V22 replay claim.

`COMPARISON.json` passed (SHA256
`d2e5800b289cdf4a52eabb45c25bebc4c4cced0be892a4d1529baf3bc99c3bed`). Its **32
ligand/mode NPZ payloads /32,000 qualification attempts** and receipts are copied to
YSU under `recovery-job0065-20261203/qualified-11716/`; every payload checksum and
the comparison hash were verified there. See `GPU-QUALIFICATION.json`.

Canonical resume step **11716_65.2** started at **07:29:12 UTC**, only after the
comparison gate passed. It will skip the existing 9,552 saved molecules and generate
the 5,254 unsaved molecules, preserving their 1,000-attempt budgets and seed policy.
The only runtime changes are the native stale-forwarding compatibility overlay and
manifest-controlled one-ligand grouping, recorded per rank. All model-output
failures remain terminal. There is no background source reclaimer in this launcher.
Final resumed-job aggregation must include both the old prefix and new shards;
both unrestricted full-campaign audits remain mandatory before task completion.

### All generation and scoped destination gates complete; full audit running

Recovery **11716_65 /11716** completed at **08:14:13 UTC on 2026-12-03** after
**3,392 allocated seconds**; its canonical step `.2` ran **07:29:12–08:14:13 UTC**
(2,701 seconds). Main, batch and all three steps are `COMPLETED/0:0`. The new
workers' minimum free VRAM was **24.9737537%**. This minimum covers the successful
recovery workers, not the earlier failed partial job.

Full job-65 aggregation passed for **14,806 structures /14,806,000 attempts**:
**13,448,710 accepted geometries**, **1,290,080 graph mismatches** and **67,210 parse
errors**; **16 shards /11,667,043,685 bytes**. The source proof validates both the
eight preserved-prefix shards and the eight new shards, including recovery
sidecars. The original fresh-run watcher rejected the prefix/new-report union;
that was an unsupported audit scope, not another generation failure. Its diagnostic
is retained in `recovery-job0065-20261203/legacy-fresh-watcher-scope.json`.
The resume-aware `operator-controls/job0065-resumed-source-audit.py` passed.
Full selected-job destination checks passed every payload checksum,
**14,806,000 attempt joins** and **832,751,876 finite float32 atom rows**.

The cumulative **jobs-0000-0065-production_checkpoint.json** passed with:

- **1,763,929 structures /1,272,210,150 canonical terminal attempts**;
- **1,260,709,741 accepted geometries /11,500,409 retained model-output failures**;
- **38,379,710,447 coordinate atom rows**;
- **896 canonical shards /480,641,874,530 payload bytes**.

Both unrestricted full-campaign commands were then actually started, without
`--jobs`, using the byte-identical `provenance/campaign` mirror.
`completion_audit.json` passed at **08:23:32 UTC**, with `audit_scope: campaign`
and all 66 jobs. The unchanged standard-reader coordinate verifier is still
reading the full dataset; selected gates are not substituted for its final proof.
Its source SHA256 remains
`a196453c3b61d816b819bd832ac1a266ffb6edd1e50b6d1a9deafdc2026e3393`.

`provenance/slurm_allocation_accounting.json` reconciles **73 main allocations**:
**519.482222 B200 GPU-hours**, consisting of **508.215556** for 66 eventual-success
allocations, **9.8** for the partially successful original job 65, **0.308889** for
the four pre-model startup failures, **0.442222** for the rejected qualification
setup, and **0.715556** for the failed native-control memory qualification.
The partial original produced durable data; its entire 9.8 GPU-hours is not
classified as wasted. Successful recovery includes both comparison modes.
Child steps are not counted twice, and separate prelaunch optimization/qualification
allocations are excluded. Final zero-accepted-molecule statistics and a quiescent
source reclaim remain gated on both unrestricted proofs.

### Both unrestricted audits and final outcome statistics passed

The unchanged standard-reader coordinate audit completed successfully at
**2026-12-03 09:35:00 UTC**, using Zarr **3.2.1**. Both commands ran without
`--jobs`; both proofs cover all **66 jobs /1,763,929 structures /1,272,210,150
terminal attempts /896 shards**. Every payload checksum passed, all attempt and
ensemble coordinate joins/ranges/null masks agreed, and all **38,379,710,447 atom
rows** were finite float32. The verifier source hash remained
`a196453c3b61d816b819bd832ac1a266ffb6edd1e50b6d1a9deafdc2026e3393` throughout.

Final proof SHA256 values:

- `completion_audit.json`: `92c04d65bc72c54f568014fae46109eadfba87b46576c481cc1f3f77802f45a2`;
- `coordinate_audit.json`: `fffa4fc8d4e04f8226d2e052a70cef91e5012ce597d2638cfb5736b6d9702a89`.

The gated read-only `provenance/final_dataset_statistics.py` passed at
**09:35:53 UTC**. It reconciled all ensemble rows, 528 winning rank reports, the
saved job-65 prefix plus new shards exactly once, and all failure categories read
from `failures.parquet` against the generation reports. See
`final_dataset_statistics.json` in the YSU run directory.

| Strict rotors | Attempts/structure | Structures | Accepted geometries | Terminal failures | Structures with zero accepted geometry |
|---:|---:|---:|---:|---:|---:|
| 0–2 | 10 | 243,885 | 2,416,491 | 22,359 | 305 |
| 3 | 100 | 218,893 | 21,739,326 | 149,974 | 88 |
| 4 | 800 | 266,345 | 211,554,269 | 1,521,731 | 43 |
| 5+ | 1,000 | 1,034,806 | 1,024,999,655 | 9,806,345 | 209 |
| **Total** | — | **1,763,929** | **1,260,709,741** | **11,500,409** | **645** |

**1,763,284 structures** have at least one accepted geometry. The 645 zero-accepted
structures retain their topology and every terminal attempt/failure; none was
removed or topped up. Failure reasons total **10,866,597 graph mismatches**,
**633,738 parse errors**, and **74 no-span failures**. Parser/graph/finite-coordinate
acceptance is **99.0960291%**, not a uniqueness, physical-quality, energy or
experimentally confirmed stereo claim. All accepted coordinates remain unminimized.

Canonical shard payload is **480,641,874,530 bytes** (480.64 GB /447.63 GiB),
excluding input mirrors, receipts and operational evidence. Its coordinate rows
represent **460,556,525,364 raw float32 coordinate bytes** before chunk padding.
`provenance/slurm_resource_timeline.json` integrates the 73 allocations without
double-counting steps: generation spanned **57.988889 hours**, with **519.482222
allocated B200 GPU-hours** and a **16-GPU peak**. Each allocation used eight GPUs;
the existing array's externally increased concurrency produced **28,597 seconds
(7.943611 hours)** with two active allocations. Do not describe this as a serial
eight-GPU campaign for its entire duration. The operator did not infer permission
for resource expansion from that external setting; the job-65 recovery allocations
were sequential eight-GPU jobs after job 64 ended.

Exact archives passed native SHA256 comparisons: **146 production logs /225,503,480
bytes**, **35 frozen V22 runtime files /279,139 bytes**, **9 FSQ/CoordToken source
files /93,322 bytes**, and **13 tokenizer/model metadata files /19,657,460 bytes**.
Model/decoder weight payloads were not copied into these small metadata archives;
their native paths and full hashes remain pinned. The final test rerun passed all
**87 relevant tests**; the full suite had **546 passed, 1 skipped and the same
2 unrelated pre-existing missing dashboard-asset/table failures**. The test-created
zero-byte dashboard SQLite was removed; no user database or canonical dataset
payload was changed.

The owned offload loop exited cleanly after both audits passed. Final native
receipt/file-inventory reconciliation and source reclamation are still in progress;
no source copy has been deleted by this final cleanup yet. A first read-only native
reconciliation exceeded its 55-second I/O deadline; the same complete checks are
being retried with a configurable longer deadline, not reduced validation.

### Operational close-out complete; final receipt published

The longer-deadline read-only source check passed the **same full checks**: all
**896 native acknowledgements** matched YSU, and the remaining **40 sealed source
copies** had exactly their expected manifest file inventory, sizes and metadata
hashes, with no unexpected files or symlinks. Only `verified_at_unix` is excluded
from the stable receipt digest; full ligand IDs, payload hashes, byte counts and
paths remain protected.

After the owned pull loop had exited cleanly, one unmodified native `transfer
reclaim` sweep ran **09:39:55–09:46:48 UTC** from clean pinned **64c7a1e4**. A guard
also reconfirmed the qualified private interpreter and an empty queue for all
owned campaign arrays. It revalidated source payloads and reclaimed exactly
**40 copies /29,595,810,989 bytes**. These copies remain recoverable from the
verified canonical YSU data. No weight, environment, cache, log, control record or
YSU payload was deleted.

The final read-only post-reclaim reconciliation passed at **09:47:34 UTC**:
**896 returned receipts /896 reclaim tombstones**, zero retained source shards,
zero partial/reclaiming directories, zero unexpected entries and zero symlinks in
either run spool. Before/after stable-receipt SHA256 is identical:
`58581f5e65e57f26a96b2e49ed32d60be087b1e58836bde76bfed687fb555ac7`.
Native free-space snapshots were approximately **200.03 GiB fs1 /423.06 GiB fs2**;
these are observed shared capacities, not reservations.

Only the identity-checked owned monitor was then sent SIGTERM (expected exit 143).
The owned pull loop had exited 0; its `STOP_PULL` marker remains intentionally.
No other Slurm task, process or service was stopped. Historical failed allocations
remain `FAILED` in accounting; their successful logical-job replacements are
separately recorded. Nothing was relabeled as an allocation that never failed.

Final evidence is under:

```text
/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final
```

`CAMPAIGN_COMPLETE.json` was built only after all mandatory gates passed, at
**09:48:49 UTC**. Its SHA256 is
`1c20af1de8c7b0fb7fe5be340437e4638ed38e8535e35106c0fa9c202d7ce209`.
`provenance/final_evidence_manifest.json` pins **36 core proof files** and has SHA256
`d853de9b2a4b5a9a905f277430c90c2b7d3363a4a46943135758392e097adde7`.
Exact frozen input/runtime/tokenizer/log inventories have their own validation
reports referenced by that registry; canonical payloads are protected by all
896 shard manifests/receipts and the unrestricted full coordinate audit.
`provenance/receipts-before-reclaim.json`, `receipts-after-reclaim.json`,
`source-reclaim.json` and `owned-loop-shutdown.json` retain the close-out proofs.

The run's `README.txt` explains the topology-SDF/float32-Zarr/Parquet join and
scientific limitations. Accepted geometry remains raw, unminimized and not claimed
unique or physically validated. The 645 zero-accepted structures remain explicit
budget-complete records. Qualification outputs and lost in-memory work are separate
overhead, never additional canonical attempts. No GPU work or further source
cleanup remains; do not submit the completed campaign again.
