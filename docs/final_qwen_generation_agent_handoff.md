# Agent handoff: continue final ChEMBL 34 Qwen generation

## Mission and authority

Qualification is complete. The user has now authorized the agent to submit the
remaining production jobs after job 0 passes, monitor continuously, diagnose and
recover infrastructure failures, and continue until the complete dataset is generated,
transferred and audited. This supersedes the earlier user-owned-launch/mandatory-stop
instructions. Read the completed evidence in
[`final_qwen_generation_validation_20261130.md`](final_qwen_generation_validation_20261130.md).
**Four GPUs are validation-only. The main generation always uses eight B200s and the
frozen eight-rank production campaign.** No output from a four-GPU qualification run
is part of the final dataset.

The agent may submit/retry this campaign's jobs, transfer output, make minimal tested
fixes, and commit/push regularly. Do not interfere with another Slurm job or bring a
down node back into service; the user is arranging administrator activation.

## Completed campaign

**Complete on 2026-12-03:** all **66 logical jobs (0–65)** have
finished generation and are on YSU. Both unrestricted full-campaign audits passed,
including the standard-reader coordinate check at **09:35:00 UTC**. They cover
**1,763,929 structures**, **1,272,210,150 terminal attempts**, **1,260,709,741 accepted
geometries**, **11,500,409 retained model-output failures**, **896 shards**, and
**480,641,874,530 payload bytes**. Every payload checksum and all attempt/coordinate
joins passed; all coordinates are finite float32. Both proofs have campaign scope
and all 66 job IDs, not a selected-job substitute. Final statistics passed:
**1,763,284 structures have an accepted geometry; 645 have none** after their full
attempt budgets. Their topologies and failures remain recorded, with no top-ups.
No further GPU job is needed.

Recovery **11716_65 /11716** ended at **08:14:13 UTC**, main/batch/steps all
`COMPLETED/0:0`. It preserved the 9,552-molecule prefix and generated the 5,254
unsaved tail molecules only. Job 65's full source gate and destination coordinate
audit passed for **14,806 structures /14,806,000 attempts**. Its one-ligand cap
applies only to the recovered tail; do not relabel that tail as pristine unpatched
V22. The source base checkout remains clean `64c7a1e4`.

Operational close-out also passed: all **896 returned receipts and reclaim
tombstones** match; neither run spool has retained, partial/reclaiming or unexpected
shard entries or symlinks. The final **40 verified source copies /29,595,810,989
bytes** were reclaimed after both unrestricted proofs passed. All canonical data
remains on YSU; weights, environments, caches, logs and control records were
preserved. The owned offload loop exited cleanly after `STOP_PULL`, and only the
identity-checked owned monitor was terminated. No other job was stopped.

Slurm accounting proves **519.482222 allocated B200 GPU-hours across 73 main
allocations**; child steps are not counted twice and separate prelaunch optimization
is excluded. All 146 production logs are archived and checksum-verified. The
campaign's actual concurrency history includes a 16-GPU peak; see the final
validation timeline rather than assuming serial eight-GPU use throughout.

Final data and evidence root:

```text
/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/chembl34-qwen-v22-v4-final
```

Read its `README.txt`, `final_dataset_statistics.json` and `CAMPAIGN_COMPLETE.json`.
The completion receipt SHA256 is
`1c20af1de8c7b0fb7fe5be340437e4638ed38e8535e35106c0fa9c202d7ce209`;
`provenance/final_evidence_manifest.json` pins 36 core proof files. **No submission,
generation retry, further top-up or cleanup remains required.** Earlier snapshots
below are history, not an instruction to resubmit completed work.

### Earlier continuation snapshots

Generation had passed jobs **0–64**, with **1,749,123 structures** and
**1,257,404,150 terminal attempts**. Jobs **0–64 are fully durable/audited on YSU**:
**1,749,123 structures**, **1,257,404,150 attempts**, **880 shards**, **468,974,830,845
bytes**. All four startup-failure retries are now fully durable/audited.
**Original jobs 39–42 failed before model startup after a compute-node Python-build
change. Their four retries have now passed every durable gate.** The existing originals
**43–65 were released only after retry 42 passed and exited**, without resubmission.
Existing task **10615_64 /11686** completed at **06:35:09 UTC on December 3**
and passed every durable gate by **06:40 UTC**. **10615_65 /10615 failed at 06:14:21 UTC** after
4,410 allocated seconds: V22's final-only scheduler rejected a supported native
asynchronous preemption output. This is not an OOM or a terminal model-output failure.
Its first **8 shards /9,552 molecules /9,552,000 attempts** are verified on YSU and
must be preserved; **5,254 molecules** remain to be durably generated. Some unsealed
RAM-buffered results were lost with the failed processes. Recovery allocation
**11704_65** ran **06:45:05–06:48:24 UTC**, then failed its qualification harness
before LLM construction: V22 requires the frozen scheduler import name, not the
probe implementation's class name. It generated **zero new Qwen attempts** and no
canonical data. Its code/manifest/logs are archived under `attempt-11704/`.
The harness now keeps that frozen import name and explicitly binds/records the
actual native or fixed probe class. Second qualification **11705_65** ran
**06:55:09–07:00:31 UTC** and stopped on the 5% VRAM floor; a native-control
allocation retry saw only about 130 MB free. Its four completed reference ligand
payloads and all logs are archived under `attempt-11705/`, not canonical data.
Current recovery **11716_65 /11716** started on `b200-8c` at **07:17:41 UTC**.
Its manifest-controlled **one-ligand group cap** (1,000
requests, not 2,000) applies only to the 5,254 unsaved tail molecules. Budgets, per-attempt
seeds, model/sampling settings, decoder and raw geometry handling remain unchanged.
**87 focused tests pass. GPU qualification has now passed**: 16,000 paired attempts
have identical tokens/seeds/statuses and 10,933 accepted geometries have identical
coordinate bits; both modes stayed above **22.4366% free VRAM**. Canonical resume
step **11716_65.2** started at **07:29:12 UTC** and is warming up. Every attempt has
a separate versioned staging directory. Recovery uses one eight-GPU allocation
without increasing campaign concurrency. The original native runtime is untouched.

Recovery entrypoints are `scripts/b200_final_generation/preemption_recovery.py`,
`preemption_probe.py`, `preemption_recovery_slot.sh` and
`preemption_recovery_8xb200.sbatch`. An immutable recovery manifest must checksum
the overlay and entrypoints, original base worker, deployment, resolved config and
stage manifest. The eight-GPU allocation first compares native and fixed schedulers
on 16 difficult ligands, 1,000 attempts each per mode (**32,000 extra qualification
attempts**, never canonical data). It now uses the same one-ligand groups,
generation/decode overlap and full remaining decoder-shape warmup as the retry.
Every token, seed, status and accepted coordinate bit must match. Stale handling is
also checked on CPU by executing the actual pinned native and fixed helper bodies
(four passing cases); safer GPU grouping may avoid preemption, so GPU branch
observation is reported but no longer required. The 5% VRAM floor is unchanged.
Only then may the
same allocation resume job 65, using the original worker's receipt-based skipping.
Every recovered rank writes a `SCHEDULER_RECOVERY.json` sidecar: base V22 files and
config remain unchanged, but recovered shards explicitly have this compatibility
overlay and one-ligand grouping override. Do not claim their runtime is pristine unpatched V22. No competing source
reclaimer runs in this recovery launcher.
The active immutable manifest is `recovery-job0065-20261203/recovery-manifest-v4.json`;
native staging ends in `job0065-preemption-20261203-v4`. See `GPU-QUALIFICATION.json`
and the checksum-verified `qualified-11716/` backup in that YSU recovery directory.
The resumed source/generation gate must use
`operator-controls/job0065-resumed-source-audit.py`, not the old fresh-run-only
source watcher, which cannot aggregate the saved prefix with new report-only shards.
The scheduler throttle was changed back to **2 a second time**, after this operator's
earlier restoration to 1. The actor is not established. **At that second concurrency
change, no second override, GPU submission or cancellation was made by this operator.**
The later job-65 recovery allocations above are sequential, eight GPUs each.
The user question about
8 versus 16 GPUs remains unanswered; **do not treat a preselected answer or the
external scheduler setting as authorization to increase resources yourself**.
Read-only monitoring and data verification continue for existing campaign jobs.
Do not repeatedly fight another operator's scheduler changes; clarify intent before
further scheduler expansion or runtime redesign.

For data safety, supported source-reclaim stop controls were applied to allocations
**11676–11686 and 10615** in the native run control directory. These do **not** stop inference
or transfers and cannot cancel an in-flight sweep. The mandatory startup sweep can
still overlap another allocation before a marker takes effect. Jobs 56–57 emitted
cleanup tracebacks naming job-54/55 source paths. Every mentioned destination shard
and chunk passed targeted checks, and full job-54/55 coordinate/coverage audits
passed. **No destination data loss was found and no generation was repeated.**
Evidence: `jobs-0056-0057-cleanup_resolution.json`. The monitor acknowledges only
exact stable traceback digests; new errors, failed jobs and stalled workers still
alert. At 23:40 UTC, three already-receipted sealed source copies remained; physical
retained copies are not transfer backlog. Job 59 subsequently reported an unsafe/
vanished job-57 source target during its startup sweep. The target's returned
receipt and reclaim tombstone matched YSU; full native job-57 snapshots and full
destination checks passed. See `job-0059-cleanup_resolution.json`. Only its exact
investigated traceback is acknowledged; this was not an inference failure.

The archived estimate for full frozen jobs 54–65 is **121,423,896,000 bytes** as
their all-attempts-accepted raw coordinate upper bound; a **15% planning allowance**
gives **139,637,480,400 bytes**, not a hard metadata/failure-token bound. Native free
space was approximately **209 + 424 GiB** when the original controls were applied.
Keep all disk guards enabled; do not run competing reclaimers. Before a manual
receipt-backed sweep, ensure all
per-job reclaimers have quiesced and no new job is starting. New jobs remove their
own stop marker on startup, so controls must be applied after startup if this
temporary retention strategy is still needed. No frozen source/model/index changed.

The earlier temporary 52/53 overlap lasted **21:14:17–21:19:43 UTC** and was followed
by the first throttle restoration. The second 53/54 overlap lasted
**22:19:27–22:20:58 UTC**. See `job-0053-concurrency_change_observation.json` and
the validation timeline; resource preference remains unresolved.

Job 52's main/batch/worker steps and all eight completion reports passed. Two
receipt-backed cleanup loops overlapped and emitted validation/deletion tracebacks;
native eager validation passed all 16 payloads, and full destination checks passed
for both mentioned shards/chunks. **Full job-52 coordinate and cumulative coverage
audits have now passed**: every payload checksum, all 20,000,000 attempt joins,
offsets and finite float32 values were checked. No destination data loss was found,
and no attempts were regenerated. See `job-0052-cleanup_resolution.json`; the earlier
pending observation is retained for chronology. Native source remains `64c7a1e4`.

Previous task 52 ran on `b200-8c`; read-only checks inside its existing allocation
confirmed eight B200s with matching memory/driver, the qualified pinned interpreter
and unchanged resolved configuration. See `job-0052-node_change_observation.json`.
Those checks made zero generation attempts or environment changes and did not
perform a numerical replay qualification.
Job 53 has since completed. Its eager source watcher missed one already-reclaimed
shard (`shard_j0053_r01_00001`); this was **not** a generation failure. All 16 native
returned receipts/reclaim tombstones, exact frozen ligand/rank inventory, and YSU
receipt hashes were reconciled. Full destination payload/coordinate/coverage audits
passed. `job-0053-source_validation.json` explicitly records that the eager payload
audit was incomplete; no pre-reclaim validation result was invented and no attempt
was repeated. Use destination audits as the authoritative durability proof.

Job 55's eager watcher also missed `shard_j0055_r01_00001`, but that source path
was still present during a subsequent inspection. Do **not** infer source reclamation
merely from a missing snapshot. Returned receipts, remaining native payloads and
reclaim tombstones were reconciled for all 16 shards; full destination audits passed.
The read-only watcher now rescans once after all eight completion reports appear,
covering shards sealed between its earlier directory snapshot and completion check.
The exact preserved script and zero-GPU regression proof are in
`operator-controls/eager-source-audit.py` and
`operator-controls/eager-source-audit-rescan-regression.json` in the YSU run directory.
Jobs 58 onward use it. Jobs 56–57 used the original watcher: 57 passed all 16 native
snapshots, while 56 missed final snapshots `r02_00001` and `r07_00001` and needed
the honest receipt-backed fallback. Its first read-only reconciliation encountered
`ESTALE` during cleanup; a subsequent attempt passed, as did the full destination
audit. No generated attempt was repeated. The corrected watchers for both jobs
58–59 have now passed all 16 native snapshots each. Native inference/source remains
frozen; a read-only pin check at **02:18 UTC** reconfirmed clean `64c7a1e4`, config
SHA256 `139c69ba…fbad3` and private interpreter SHA256 `e50d468e…bb150f`.

The YSU run now includes an exact input mirror under `provenance/`: the complete
Qwen SMILES list plus original README/checksum manifest, all 66 frozen campaign
CSVs and campaign JSON, and the native resolved production configuration.
`provenance/input_bundle_validation.json` verifies **71 files /218,731,673 bytes**.
This is a Qwen-only bundle: the original index manifest also names full-master
sidecars that are not copied. No input was modified or recompiled. Final full
audits can use `provenance/campaign` as their campaign root; its SHA256 is unchanged.
Both final audits must still omit `--jobs` and require the complete campaign.

Jobs 60–63 passed every native and destination check without new operational
failures or generation retries. See `jobs-0000-0063-production_checkpoint.json`.
Exactly **14,806 structures /14,806,000 attempts** remain beyond the job-64 durable
checkpoint, all in the partially saved failed job 65. Its 9,552-molecule prefix is
already saved separately, leaving **5,254 molecules** to durably generate. The
job-65 recovery gate must aggregate those eight prior shards with new completion
reports; fresh-run-only gates and report-only shard unions are not valid for this
resume. Both unrestricted final audits remain mandatory. Keep source reclamation single-owner
and quiescent for final cleanup; never treat retained source copies as new attempts.
Inspect live state; do not submit the entire campaign again.

**Capacity interruption resolved:** Weka crossed the 64-GB offload floor at
approximately **08:23 UTC**, then reached zero free space. Source data remained
retained while the guard deferred transfers. Headroom returned at **09:36 UTC**
and subsequently exceeded **12,000 GiB**; inspect live shared capacity, not this
snapshot. Keep every guard enabled; no overflow destination is approved or used,
and no unrelated cleanup was performed by this operator. Incident evidence is
`job-0040-storage_guard_crossing.json`, `storage-headroom-question-job40-floor.json`
and `job-0040-offload_deferred.json` in the YSU run directory.

Small **operator metadata only** is temporarily cached at
`/tmp/casf-final-generation-ops-poOiMP`, created when Weka was full. It contains job 41's
`control/job-0041` reports and generation/source gates, plus the current read-only
monitor script/control. **No generated molecular payload is stored there.**
All cached job-41 reports/gates have been mirrored exactly to the approved YSU
run directory. Keep this cache while its monitor is active. The monitor still
measures the approved Weka destination, not the much larger temporary filesystem.
Job 41's ten control/gate files were mirrored with exact SHA256 equality after
headroom returned at approximately **09:36 UTC**; the cache remains in place for
monitoring and future capacity interruptions. The original pull loop resumed
automatically on Weka without a restart or destination/guard change. Headroom
is shared and not reserved; keep monitoring it.
After headroom returned, two full-sized job-40 partials needed a guarded checksum
retry: one zero-filled chunk per partial was repaired from intact source, without
new GPU attempts. The tested YSU-only fix is committed as `1fee393bd`; **do not
pull it into the pinned native generation checkout**. See
`job-0040-corrupt_partial_diagnosis.json` and `job-0040-repair_verified.json`.
Jobs 40–41 are now fully verified; the acknowledged sealed-source backlog reached
zero by **10:01 UTC**. The owned pull loop was restarted once for this tested fix,
still with eight streams and the 64-GB floor. No partials remain from this incident.

The project Qwen venv now points to the checksummed August-build CPython copy at
`/mnt/fs2/casf-chembl34/final-generation/interpreter/cpython-3.12.3-e50d468e8b0adfb0/python3.12`.
The former link is preserved as `bin/python.system-link-before-20261202` in that
venv. System Python, native source `64c7a1e4`, resolved config and cache were not
modified. See `interpreter-recovery-20261202.json` and
`interpreter-recovery-preflight.json` in the YSU run directory and the runbook.
The timeline below preserves earlier checkpoints.

Read-only storage sizing after job 32 gives **282,365,364,000 bytes** as the upper
bound on remaining raw accepted float32 coordinate values if every attempt
succeeds. A **15% planning allowance** gives approximately **325 GB remaining**,
not a complete payload bound. Evidence is
`remaining-coordinate-storage-envelope-after-job32.json` in the YSU run directory.
Keep all disk guards; shared free space is not reserved, and overflow approval
remains pending. No alternate destination has been used.

- Production run ID: `chembl34-qwen-v22-v4-final`.
- Slurm **10576_0** started on `b200-8d` at 22:14:53 UTC on 2026-11-30 after
  administrator activation and **passed** in 13 minutes 24 seconds. All eight workers
  completed: 243,885 structures, 2,438,850 attempts, 2,416,491 accepted geometries,
  21,394 graph mismatches and 965 parse errors. Minimum free VRAM was 21.8247%.
  All eight shards (1,184,959,077 bytes) were verified on YSU; scoped coverage and
  all-attempt coordinate-offset/finite-float32 checks passed. Verified remote copies
  were reclaimed. See `job-0000-completion_audit.json` in the final-run YSU directory.
- Jobs **1–65 were submitted as Slurm array 10615**, with `%1` concurrency and the
  same run ID. Task **10615_1** completed successfully in 48:03: all eight reports
  cover 200,000 structures and 20,000,000 attempts, with 19,866,756 accepted
  geometries and 133,244 retained failures. Its eight shards passed verified transfer,
  coverage and all-attempt coordinate checks. Task **10615_2** also passed in 10:49:
  18,893 structures, 1,889,300 attempts, 1,872,570 accepted geometries, minimum free
  VRAM 15.7111%; its eight shards passed the same durable checks.
  Jobs 0–2 are durable: **462,778 structures, 24,328,150 attempts, 24 shards,
  8,133,723,626 bytes**. See `jobs-0000-0002-production_checkpoint.json` and the
  cumulative coverage audit in the final-run YSU directory.
  Task **10615_3** passed generation in 38:12: 25,000 structures, 20,000,000 attempts,
  19,746,386 accepted geometries, 253,614 retained failures, minimum free VRAM
  37.5665%. Its eight shards passed verified transfer, coverage and coordinate checks.
  Jobs **0–3 are durable**: 487,778 structures, 44,328,150 attempts, 32 shards and
  12,329,321,990 bytes. Latest evidence is
  `jobs-0000-0003-production_checkpoint.json` and its cumulative completion audit.
  Task **10615_4** started on `b200-8d` at 00:10:22 UTC on 2026-12-01 (numeric
  allocation ID 10721) and passed generation in 44:06: 25,000 structures,
  20,000,000 attempts, 19,815,150 accepted geometries, 184,850 retained failures,
  minimum free VRAM 35.0305%. Its eight shards passed verified transfer and the
  reusable standard-reader coordinate/identity audit.
  Jobs **0–4 are durable**: 512,778 structures, 64,328,150 attempts, 40 shards and
  17,368,421,096 bytes. Latest evidence is `jobs-0000-0004-coordinate_audit.json`
  and `jobs-0000-0004-production_checkpoint.json` in the final-run YSU directory.
  Task **10615_5** started at 00:54:56 UTC on 2026-12-01 on the same node (numeric
  allocation ID 10795) and passed generation in 46:57: 25,000 structures,
  20,000,000 attempts, 19,830,279 accepted geometries, 169,721 retained failures,
  minimum free VRAM 34.3183%. Its eight shards passed verified transfer and the
  standard-reader coordinate/identity audit.
  Jobs **0–5 are durable**: 537,778 structures, 84,328,150 attempts, 48 shards and
  22,808,168,417 bytes. Latest evidence is `job-0005-coordinate_audit.json`,
  `jobs-0000-0005-completion_audit.json` and `jobs-0000-0005-production_checkpoint.json`.
  Task **10615_6** started at 01:41:56 UTC on 2026-12-01 on the same node (numeric
  allocation ID 10873) and passed generation in 48:26: 25,000 structures,
  20,000,000 attempts, 19,870,683 accepted geometries, 129,317 retained failures,
  minimum free VRAM 34.2845%. Its eight sealed shards (5,786,219,549 bytes) passed
  native source checks while Weka was below its floor. Headroom returned at 02:51 UTC;
  automatic offload subsequently completed, destination coordinate/identity checks
  passed, and all eight acknowledged source copies were reclaimed.
  Jobs **0–6 are durable**: 562,778 structures, 104,328,150 attempts, 56 shards and
  28,594,387,966 bytes. Latest evidence is `job-0006-coordinate_audit.json`,
  `jobs-0000-0006-completion_audit.json` and `jobs-0000-0006-production_checkpoint.json`.
  Task **10615_7** started at 02:30:26 UTC on 2026-12-01 on the same node (numeric
  allocation ID 10932) and passed generation in 50:39: 25,000 structures,
  20,000,000 attempts, 19,880,795 accepted geometries, 119,205 retained failures,
  minimum free VRAM 33.9561%. Its eight completion reports are copied to YSU
  `control/job-0007`; all eight shards passed verified offload and the standard-reader
  coordinate/identity audit, and acknowledged source copies were reclaimed.
  Jobs **0–7 are durable**: 587,778 structures, 124,328,150 attempts, 64 shards and
  34,657,964,621 bytes. Latest evidence is `job-0007-coordinate_audit.json`,
  `jobs-0000-0007-completion_audit.json` and `jobs-0000-0007-production_checkpoint.json`.
  Task **10615_8** started at 03:21:21 UTC on 2026-12-01 on the same node (numeric
  allocation ID 10987) and passed generation in 52:53: 25,000 structures,
  20,000,000 attempts, 19,882,086 accepted geometries, 117,914 retained failures,
  minimum free VRAM 33.5362%. Its eight completion reports are copied to YSU
  `control/job-0008`; they name **16 shards**, not eight. All sixteen are now verified
  on YSU (6,346,092,833 bytes), passed the standard-reader coordinate/identity audit,
  and their acknowledged source copies were reclaimed after headroom returned.
  Task **10615_9** started at 04:14:21 UTC on 2026-12-01 on the same node (numeric
  allocation ID 11028) and passed generation in 55:34: 25,000 structures,
  20,000,000 attempts, 19,884,269 accepted geometries, 115,731 retained failures,
  minimum free VRAM 32.5381%. All sixteen retained source shards passed independent
  native checksum and frozen ligand/rank-coverage checks: 6,638,792,184 bytes.
  See `job-0009-generation_gate.json` and `job-0009-source_validation.json` on YSU.
  All sixteen subsequently passed verified offload and the standard-reader audit;
  acknowledged source copies were reclaimed. Jobs **0–9 are durable**:
  **637,778 structures, 164,328,150 attempts, 96 shards and 47,642,849,638 bytes**.
  Latest evidence is `jobs-0008-0009-coordinate_audit.json`,
  `jobs-0000-0009-completion_audit.json` and `jobs-0000-0009-production_checkpoint.json`.
  Task **10615_10** started at 05:10:21 UTC on 2026-12-01 on the same node (numeric
  allocation ID 11075) and passed generation in 57:27: 25,000 structures,
  20,000,000 attempts, 19,912,186 accepted geometries, 87,814 retained failures,
  minimum free VRAM 33.3769%. Its sixteen shards passed verified offload and the
  standard-reader coordinate/identity audit; acknowledged source copies were
  reclaimed. Jobs **0–10 are durable**: **662,778 structures, 184,328,150 attempts,
  112 shards and 54,665,668,627 bytes**. Latest evidence is
  `job-0010-coordinate_audit.json`, `jobs-0000-0010-completion_audit.json` and
  `jobs-0000-0010-production_checkpoint.json`.
  Task **10615_11** started at 06:07:56 UTC on 2026-12-01 on the same node (numeric
  allocation ID 11125) and passed generation in 1:01:28: 25,000 structures,
  20,000,000 attempts, 19,898,462 accepted geometries, 101,538 retained failures,
  minimum free VRAM 31.7146%. All sixteen retained source shards passed independent
  native checksum and frozen ligand/rank-coverage checks: 7,427,544,705 bytes.
  See `job-0011-generation_gate.json` and `job-0011-source_validation.json` on YSU.
  Bulk SSH is progressing slowly, with zero verified job-11 destination receipts
  at the 07:40 UTC check. This job is not yet part of the YSU durable checkpoint.
  **Update: by 10:24 UTC all sixteen were verified/reclaimed, and both destination
  audits passed.** Jobs **0–11 are now durable**: **687,778 structures**, **204,328,150
  attempts**, **202,876,113 accepted geometries**, **1,452,037 recorded failures**,
  **4,878,278,051 coordinate atom rows**, **128 shards** and **62,093,213,332 bytes**.
  Latest evidence is `job-0011-coordinate_audit.json`,
  `jobs-0000-0011-completion_audit.json` and `jobs-0000-0011-production_checkpoint.json`.
  Task **10615_12** started at 07:09:27 UTC on 2026-12-01 on the same node (numeric
  allocation ID 11172) and passed generation in 1:06:23: 25,000 structures,
  20,000,000 attempts, 19,908,172 accepted geometries, 91,828 retained failures,
  minimum free VRAM 31.1485%. All sixteen retained source shards passed independent
  native checksum and frozen ligand/rank-coverage checks: 8,013,358,447 bytes.
  See `job-0012-generation_gate.json` and `job-0012-source_validation.json` on YSU.
  **Update: at approximately 12:04 UTC all sixteen were verified/reclaimed.** Both
  destination audits passed: jobs **0–12 are now durable** with **712,778 structures**,
  **224,328,150 attempts**, **222,784,285 accepted geometries**, **1,543,865 recorded
  failures**, **5,524,383,747 coordinate atom rows**, **144 shards** and
  **70,106,571,779 bytes**. Latest evidence is `job-0012-coordinate_audit.json`,
  `jobs-0000-0012-completion_audit.json` and `jobs-0000-0012-production_checkpoint.json`.
  Generation is complete through job 12 (712,778 structures, 224,328,150 attempts),
  but the full-job YSU checkpoint remains 0–10. At job-12 completion, jobs 11/12 had
  32 source-retained shards totaling 15,440,903,152 bytes. Bulk SSH continues making
  slow progress; by 09:07 UTC, 14/16 job-11 shards were verified/reclaimed, totaling
  6,499,368,552 bytes. The remaining two and all sixteen job-12 shards were retained.
  Task **10615_13** started at 08:15:57 UTC on 2026-12-01 on the same node (numeric
  allocation ID 11217). It is the final 800-attempt tail: **16,345 ligands and
  13,076,000 attempts**, not a full 25,000-ligand/20-million-attempt job. Rank 0 has
  2,044 ligands; ranks 1–7 have 2,043 each. Derive expected counts from the frozen
  manifest rather than assuming every job has equal size. It **passed** at
  **09:10:18 UTC**, exit **0:0**, in **54:21**: 12,925,801 accepted geometries,
  136,369 graph mismatches, 13,787 parse errors and 43 no-span outputs. All eight
  reports passed the frozen checks; minimum free VRAM was **18.0115%**. The eight
  sealed shards are awaiting offload, not yet part of the durable YSU checkpoint.
  All eight passed native checksums and frozen CSV ligand/rank coverage:
  **6,191,380,055 bytes**. See `job-0013-generation_gate.json` and
  `job-0013-source_validation.json` on YSU.
  **Update: by 13:39 UTC all eight were verified/reclaimed; both destination audits
  subsequently passed.** Jobs **0–13 are now durable**: **729,123 structures**,
  **237,404,150 attempts**, **235,710,086 accepted geometries**, **1,694,064 recorded
  failures**, **6,018,123,453 coordinate atom rows**, **152 shards** and
  **76,297,951,834 bytes**. This completes all 10/100/800-attempt cohorts. Evidence
  is `job-0013-coordinate_audit.json`, `jobs-0000-0013-completion_audit.json` and
  `jobs-0000-0013-production_checkpoint.json`.
  Generation has completed jobs **0–24**: **949,123 structures**, **457,404,150
  terminal attempts**, **453,326,058 accepted geometries** and **4,078,092 recorded
  model-output failures**. The durable full-job checkpoint is now **0–20**.
  Task **10615_14** started at **09:10:21 UTC on 2026-12-01** on `b200-8d`, numeric
  allocation **11403**. This begins the 1,000-attempt tier: **20,000 structures and
  20,000,000 attempts**, 2,500 structures per rank. It **passed** at **09:46:02 UTC**
  with exit **0:0** in **35:41**: 19,732,896 accepted geometries, 256,421 graph
  mismatches and 10,683 parse errors. Minimum free VRAM was **36.8445%**. All eight
  sealed source shards passed native checksums and frozen CSV ligand/rank coverage:
  **4,054,723,525 bytes**. See `job-0014-generation_gate.json` and
  `job-0014-source_validation.json`; verified offload and YSU coordinate checks are
  still pending, so the durable checkpoint remains jobs 0–10.
  **Update: by 14:10 UTC all eight job-14 shards were verified/reclaimed; both
  destination audits passed.** Jobs **0–14 are now durable**: **749,123 structures**,
  **257,404,150 attempts**, **255,442,982 accepted geometries**, **1,961,168 recorded
  failures**, **6,336,586,128 coordinate atom rows**, **160 shards** and
  **80,352,675,359 bytes**. Evidence is `job-0014-coordinate_audit.json`,
  `jobs-0000-0014-completion_audit.json` and `jobs-0000-0014-production_checkpoint.json`.
  Task **10615_15** started at **09:46:17 UTC on 2026-12-01** on `b200-8d`, numeric
  allocation **11408**, with **20,000 structures and 20,000,000 attempts**, 2,500
  structures per rank. It **passed** at **10:26:03 UTC**, exit **0:0**, in **39:46**:
  19,771,564 accepted geometries, 222,373 graph mismatches, 6,062 parse errors and
  one no-span output. Minimum free VRAM was **31.9906%**. All eight retained source
  shards independently passed checksums and frozen CSV ligand/rank coverage:
  **4,808,811,295 bytes**. See `job-0015-generation_gate.json` and
  `job-0015-source_validation.json`; verified offload and YSU coordinate checks
  were pending at generation completion. **Update: by 14:35 UTC all eight job-15
  shards were verified/reclaimed; both destination audits passed.** Jobs **0–15
  are now durable**: **769,123 structures**, **277,404,150 attempts**, **275,214,546
  accepted geometries**, **2,189,604 recorded failures**, **6,717,204,868 coordinate
  atom rows**, **168 shards** and **85,161,486,654 bytes**. Evidence is
  `job-0015-coordinate_audit.json`, `jobs-0000-0015-completion_audit.json` and
  `jobs-0000-0015-production_checkpoint.json`.
  Task **10615_16** started at **10:26:17 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11421**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **11:08:09 UTC**, exit **0:0**, in
  **41:52**: 19,767,224 accepted geometries, 226,476 graph mismatches and 6,300
  parse errors. Minimum free VRAM was **31.8652%**. Its eight retained source shards
  independently passed checksums and frozen CSV ligand/rank coverage:
  **5,126,137,357 bytes**. Evidence is `job-0016-generation_gate.json` and
  `job-0016-source_validation.json`; verified offload and YSU coordinate checks
  were pending at generation completion. **Update: by 15:07 UTC all job-16 shards
  were verified/reclaimed; both destination audits passed.** Jobs **0–16 are now
  durable**: **789,123 structures**, **297,404,150 attempts**, **294,981,770 accepted
  geometries**, **2,422,380 recorded failures**, **7,123,633,062 coordinate atom
  rows**, **176 shards** and **90,287,624,011 bytes**. Evidence is
  `job-0016-coordinate_audit.json`, `jobs-0000-0016-completion_audit.json` and
  `jobs-0000-0016-production_checkpoint.json`.
  Task **10615_17** started at **11:08:17 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11437**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **11:51:51 UTC**, exit **0:0**, in
  **43:34**: 19,754,733 accepted geometries, 236,671 graph mismatches, 8,595 parse
  errors and one no-span output. Minimum free VRAM was **32.1204%**. All eight
  retained source shards independently passed checksums and frozen CSV ligand/rank
  coverage: **5,357,306,771 bytes**. Evidence is `job-0017-generation_gate.json`
  and `job-0017-source_validation.json`; verified offload and YSU coordinate checks
  were pending at generation completion. **Update: by 15:39 UTC all job-17 shards
  were verified/reclaimed; both destination audits passed.** Jobs **0–17 are now
  durable**: **809,123 structures**, **317,404,150 attempts**, **314,736,503 accepted
  geometries**, **2,667,647 recorded failures**, **7,548,349,469 coordinate atom
  rows**, **184 shards** and **95,644,930,782 bytes**. Evidence is
  `job-0017-coordinate_audit.json`, `jobs-0000-0017-completion_audit.json` and
  `jobs-0000-0017-production_checkpoint.json`.
  Task **10615_18** started at **11:52:18 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11451**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **12:37:51 UTC**, exit **0:0**, in
  **45:33**: 19,745,732 accepted geometries, 245,364 graph mismatches, 8,903 parse
  errors and one no-span output. Minimum free VRAM was **31.8673%**. All eight
  retained source shards independently passed checksums and frozen CSV ligand/rank
  coverage: **5,494,834,321 bytes**. Evidence is `job-0018-generation_gate.json`
  and `job-0018-source_validation.json`; verified offload and YSU coordinate checks
  were pending at generation completion. **Update: by 16:15 UTC all job-18 shards
  were verified/reclaimed; both destination audits passed.** Jobs **0–18 are now
  durable**: **829,123 structures**, **337,404,150 attempts**, **334,482,235 accepted
  geometries**, **2,921,915 recorded failures**, **7,984,016,784 coordinate atom
  rows**, **192 shards** and **101,139,765,103 bytes**. Evidence is
  `job-0018-coordinate_audit.json`, `jobs-0000-0018-completion_audit.json` and
  `jobs-0000-0018-production_checkpoint.json`.
  Task **10615_19** started at **12:38:18 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11464**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **13:22:59 UTC**, exit **0:0**, in
  **44:41**: 19,824,279 accepted geometries, 172,826 graph mismatches and 2,895
  parse errors. Minimum free VRAM was **32.9439%**. All eight retained source shards
  independently passed checksums and frozen CSV ligand/rank coverage:
  **5,713,737,116 bytes**. Evidence is `job-0019-generation_gate.json` and
  `job-0019-source_validation.json`; verified offload and YSU coordinate checks
  were pending at generation completion. **Update: by 16:49 UTC all job-19 shards
  were verified/reclaimed; both destination audits passed.** Jobs **0–19 are now
  durable**: **849,123 structures**, **357,404,150 attempts**, **354,306,514 accepted
  geometries**, **3,097,636 recorded failures**, **8,439,975,201 coordinate atom
  rows**, **200 shards** and **106,853,502,219 bytes**. Evidence is
  `job-0019-coordinate_audit.json`, `jobs-0000-0019-completion_audit.json` and
  `jobs-0000-0019-production_checkpoint.json`.
  Task **10615_20** started at **13:23:18 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11477**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **14:10:33 UTC**, exit **0:0**, in
  **47:15**: 19,815,312 accepted geometries, 176,648 graph mismatches, 8,039 parse
  errors and one no-span output. Minimum free VRAM was **30.9511%**. All eight
  retained source shards independently passed checksums and frozen CSV ligand/rank
  coverage: **5,792,263,442 bytes**. Evidence is `job-0020-generation_gate.json`
  and `job-0020-source_validation.json`; verified offload and YSU coordinate checks
  were pending at generation completion. **Update: by 17:15 UTC all job-20 shards
  were verified/reclaimed; both destination audits passed.** Jobs **0–20 are now
  durable**: **869,123 structures**, **377,404,150 attempts**, **374,121,826 accepted
  geometries**, **3,282,324 recorded failures**, **8,902,011,135 coordinate atom
  rows**, **208 shards** and **112,645,765,661 bytes**. Evidence is
  `job-0020-coordinate_audit.json`, `jobs-0000-0020-completion_audit.json` and
  `jobs-0000-0020-production_checkpoint.json`.
  Task **10615_21** started at **14:10:48 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11491**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **14:57:15 UTC**, exit **0:0**, in
  **46:27**: 19,818,635 accepted geometries, 177,797 graph mismatches, 3,567 parse
  errors and one no-span output. Minimum free VRAM was **31.9753%**. All eight
  retained source shards independently passed checksums and frozen CSV ligand/rank
  coverage: **5,950,972,213 bytes**. Evidence is `job-0021-generation_gate.json`
  and `job-0021-source_validation.json`; verified offload and YSU coordinate checks
  remain pending. Task **10615_22** started at **14:57:18 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11519**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **15:46:09 UTC**, exit **0:0**, in
  **48:51**: 19,784,391 accepted geometries, 204,192 graph mismatches and 11,417
  parse errors. Minimum free VRAM was **30.3523%**. All eight retained source
  shards independently passed checksums and frozen CSV ligand/rank coverage:
  **5,999,362,333 bytes**. Evidence is `job-0022-generation_gate.json` and
  `job-0022-source_validation.json`; verified offload and YSU coordinate checks
  remain pending. Task **10615_23** started at **15:46:18 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11531**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **16:33:58 UTC**, exit **0:0**, in
  **47:40**: 19,827,700 accepted geometries, 169,295 graph mismatches and 3,005
  parse errors. Minimum free VRAM was **32.2949%**. All eight retained source shards
  independently passed checksums and frozen CSV ligand/rank coverage:
  **6,196,882,647 bytes**. Evidence is `job-0023-generation_gate.json` and
  `job-0023-source_validation.json`; verified offload and YSU coordinate checks
  remain pending. Task **10615_24** started at **16:34:19 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11542**, with the same **20,000-structure and
  20,000,000-attempt** budget. It **passed** at **17:24:22 UTC**, exit **0:0**, in
  **50:03**: 19,773,506 accepted geometries, 220,285 graph mismatches, 6,208 parse
  errors and one no-span output. Minimum free VRAM was **30.3076%**. All eight
  retained source shards independently passed checksums and frozen CSV ligand/rank
  coverage: **6,206,545,574 bytes**. Evidence is `job-0024-generation_gate.json`
  and `job-0024-source_validation.json`; verified offload and YSU coordinate checks
  remain pending. Task **10615_25** started at **17:24:49 UTC on 2026-12-01** on
  `b200-8d`, numeric allocation **11555**, with the same **20,000-structure and
  20,000,000-attempt** budget. Jobs 25–65 are already queued. Inspect live state;
  do not submit again.
  Retry only failed/incomplete
  campaign jobs; completed ligands are recovered from sealed shards and verified
  receipts. Continuous monitoring and final completion remain the agent's task.
- Keep only **one eight-GPU allocation across all submissions**. `%1` limits an
  individual array, not the whole campaign. Serialize retry arrays with the original
  array: wait for it to finish, or hold its pending tasks and wait for its running
  task to stop before launching a retry. Do not accidentally allocate 16 GPUs.
- The active Firebird checkout is
  `/mnt/fs2/casf-chembl34/repos/casf-benchmark`, pinned at
  `64c7a1e4bb0bc4071349e239d8ed4aa0559e1677`. **Do not pull newer documentation or
  YSU-only tooling into this checkout.** The immutable run manifest includes its
  source commit. Investigate any required generation-code change with an explicit
  provenance/recovery plan rather than bypassing that guard.
- The final-run YSU pull loop now uses **8 streams and a 64 GB destination floor**.
  A 16-shard job-8 burst exposed SSH connection resets at the former 16-stream cap.
  The old loop exited cleanly before the single replacement started at 04:20 UTC.
  No native generation code or SSH daemon setting changed. After headroom returned,
  one eight-stream pass successfully copied all 19 held shards (7,444,915,027 bytes)
  in 491.122 seconds, with no new SSH-reset errors. See
  `eight_stream_recovery_report.json`; keep this cap and the same 64 GB floor.
  It is separate from qualification loops. Confirm one live loop, inspect `pull.log`,
  and do not start duplicates. The runbook explains safe restart/launcher updates.
- Job 11's transfer exposed a separate bulk-network slowdown, not new SSH admission
  resets or a GPU failure. Seven active partial copies advanced roughly 114 MB in
  103 seconds. Source-local 4 MiB reads took 4–5 ms, while a no-destination-write SSH
  probe took 27.8 seconds. Sender TCP showed heavy retransmission and 2–3-segment
  congestion windows. A client-only QoS probe did not help; no setting was persisted.
  Root cause is not established. An administrator path check was requested through
  the user; generation and resumable transfers continue. Preserve source and partial
  copies, do not rerun completed generation, and do not change global network/memory
  settings. See `job-0011-transport_diagnosis.json`. The local near-limit memory
  observation was not supported by active pressure/drop counters; no cache or memory
  change was made.
  A further staggered read-only probe at 08:44 UTC completed all eight streams
  (0.528 MiB/s of probe payload), but sixteen streams completed only 14/16 before
  their deadlines (0.444 MiB/s of completed probe payload). These overlapped live
  transfers and are not a sustained production benchmark. Do not raise concurrency
  from this result; the live cap remains eight. See
  `job11-lossy-path-concurrency-probe.json` on YSU.
  The subsequent eight-stream pass completed all 25 remaining job-11/job-12 shards,
  **9,805,144,099 bytes**, in **12,005.270 seconds**, without a new reset error.
  This is **0.779 MiB/s of logical payload**, including verification/acknowledgments,
  not compressed-wire throughput. See `job11-job12-network_degraded_transfer_pass.json`.
  The next pass is copying jobs 13–17 with all eight streams; source buffers remain
  ample. Slow offload is a risk to final delivery time, not a generation failure.
  The administrator path question is still unanswered; no global tuning changed.
- Verify subsequent completed jobs on YSU with
  `python -m casf_benchmark.final_generation.coordinate_audit`, selecting `--jobs N`
  for a partial gate. It pairs frozen coverage with standard-Zarr/checksum checks,
  exact attempt/ligand identity and per-ligand summary/coordinate joins. Zarr 3.2.1
  is installed on YSU; the runbook includes the full command. The final audit must
  omit `--jobs`. Do not pull this YSU-only verifier into the pinned generation clone.
- Require eight worker reports, but derive the expected shard inventory from their
  `sealed_shards` lists. Larger jobs can create multiple bounded shards per worker;
  neither transfer nor coverage completion means merely finding eight receipts.
- The complete index passed both SDF stereo preservation and exact frozen V22
  `core.topology(row)` checks: 1,763,929 inputs, zero failures, zero new Qwen attempts.
  Global decoder width is at most 144; job 0 exercised 17–18 cached widths per GPU,
  versus 10–11 in the short panel, and passed the actual sampling memory floor.
- Weka free space was decreasing and below the full-dataset estimate. Check live
  capacity. At **02:23 UTC on 2026-12-01**, it fell below the live 64 GB transfer
  threshold; the pull loop correctly deferred copies and retried without deleting
  source shards. Generation continued within the protected source buffers (about
  209/498 GiB free on fs1/fs2 at that checkpoint). Do not lower any floor.
  **At 02:51 UTC, external filesystem activity restored roughly 125 GiB free.** The
  same loop resumed automatically on Weka and job 6 is now verified/offloaded.
  **At 04:17 UTC, Weka fell below the same threshold again.** The eight-stream
  replacement correctly defers new copies; three source-validated job-8 shards remain
  held. Generation continues within protected source buffers (about 208/490 GiB free
  on fs1/fs2), without repeating any attempts.
  At **05:12 UTC**, 19 sealed shards remain held (three from job 8 and sixteen from
  job 9), totaling 7,444,915,027 bytes. Source buffers still had about 202/486 GiB
  free; Weka had about 24 GiB. Generation is complete through job 9, while the
  full-job YSU coverage checkpoint remains 0–7. Do not conflate these states.
  Weka subsequently approached full, then external filesystem activity restored
  headroom above the transfer floor at **05:45 UTC**. By **05:55 UTC**, the same
  loop had transferred and acknowledged all nineteen held shards; source copies
  were reclaimed and jobs 0–9 passed durable checks. Weka had about 84 GiB free
  near 05:58 UTC. The full-dataset reserve remains unmet; continue checking capacity.
  **At 06:42 UTC, external filesystem activity restored roughly 545 GiB free on
  Weka.** The original-destination loop remains active, no alternate share has been
  used, and generation is healthy. This improves headroom materially but does not
  reserve capacity against other users or satisfy the recommended 1 TB reserve.
  **By 06:47 UTC, Weka had about 2,291 GiB free**, exceeding the recommended
  full-run reserve. The original approved destination is currently sufficient for
  the planning estimate; alternate storage is not currently needed. This remains
  shared free space, not a reservation: keep all guards and live capacity checks.
  Inspect live capacity: it can fluctuate despite the currently adequate headroom.
  An alternate durable share at `/data/mbedrosian` had about **362 GiB** free,
  but overflow use is **awaiting the user's answer**. Do not assume permission from
  a preselected question option. Do not use container-root or nearly-full home storage.

Phases 1–4 below describe the **completed qualification procedure**, retained for
reproduction and targeted requalification if necessary. Do not rerun them merely
because this is a new agent turn. The live production continuation is Phase 5.

## Source-control discipline

Work on `codex/final-generation`, which is the dedicated branch for this campaign.
Use a clean YSU working copy for new fixes/docs; never work on `main`. Keep the active
Firebird generation checkout pinned as stated above, rather than fast-forwarding it.
Record `git rev-parse HEAD` in every run manifest. If Firebird cannot authenticate to
GitHub, make a Git bundle on YSU and clone the bundle on Firebird so the checkout
still has real history. The exact V22 commit
`b83a5137c8769c7d250f616da323a4f8fc3282f2` must be present in the remote clone.

Commit and push small, reviewable checkpoints. A reasonable sequence is:

1. four-B200 replay/qualification scaffolding and tests;
2. replay comparison tooling and documentation;
3. fixes discovered by the short qualification runs;
4. final gate report and production runbook corrections.
5. production recovery fixes, operational evidence, and final completion audit.

Do not commit weights, generated conformers, campaign manifests, logs, caches,
credentials, host addresses, or Slurm output. Keep the working tree clean between
stages. Never commit a workaround that relaxes the production index, campaign,
world-size, model, decoder, or source-hash checks.

Run focused tests while editing and run the full suite before declaring the gate
passed:

```bash
source .venv/bin/activate
pytest
```

The known local dashboard database omission may leave the two dashboard tests failing;
report those separately and do not treat them as a generation-code regression.

## Frozen identities

### Historical V22 replay

Use the original V22 panel without re-canonicalizing or editing it:

```text
YSU input:
  /mnt/weka/mbedrosian/outputs/b200-throughput-pilot-20261127/deployment/inputs/primary_1k.csv
Firebird input:
  /mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/inputs/primary_1k.csv
SHA256:
  71539306ee3b158abaa0441854a7de6c91b7156590c6c17bdd15aa94ed2a1c78
```

Read `generator_prompt_smiles` unchanged. The panel has 1,000 ligands, of which 989
are neutral and 11 are charged. Retain explicit hydrogens. Each ligand gets exactly
1,000 attempts, for 1,000,000 attempts total. Rank `r` receives rows `r::4`, so each
GPU receives 250 ligands and 250,000 attempts.

The reference result is Firebird job 10498, experiment
`full_s2048_import_cache`. Its complete evidence is under:

```text
/mnt/weka/mbedrosian/outputs/b200-throughput-pilot-20261127/verified-backups/qwen-throughput-optimization-v22
```

Read these files before implementing the replay:

```text
docs/b200_v22/README.txt
docs/b200_v22/resolved-config.json
docs/b200_v22/provenance.json
<reference>/OPTIMIZATION_REPORT.json
<reference>/ENGINE_GATE_REPORT.json
<reference>/SUBMITTED_ENGINE.json
<reference>/source-manifest-engine.json
```

The complete frozen launch payload is `<reference>/code-engine/`. It includes four
launch files that were not tracked at the pinned commit. Preserve and hash-check the
whole bundle; do not reconstruct it from memory.

The physical B200 UUIDs used by V22 were:

```text
d2f3002e-15ce-7958-2502-c098f51d32be
b7b17fd3-ccea-a778-e3a0-9454cb18bf4f
a816ed4d-c8e7-0d98-1ed3-abd298489994
d94ca9c8-abd4-dfb2-3c62-bcf6320f9bb9
```

Before replay, require the UUID set on `b200-4c` to match this set. Record rank-to-UUID
assignment separately; Slurm may change rank order even when the physical set is the
same.

### Model, decoder, and runtime

Use only these identities:

```text
Qwen/CoordToken model:
  /mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/model
weight SHA256:
  d21a09fe5931140e1f21f6c7aea0a29e89b8f2e8456d6ed186726e3f75d2ca4d

CoordToken decoder:
  /mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/decoder.pt
SHA256:
  37e5aa88c6e3de1dc04e87797b24ee1289eabc05b629719e3963301711390b32

MolGen runtime:
  /mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/runtime

Python:
  /mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python
```

Expected versions are Python 3.12.3, Torch 2.14.0, vLLM 0.34.0,
Transformers 5.22.0, tokenizers 0.23.3, RDKit 2026.09.2, NumPy 2.3.5, and
PyArrow 26.0.1. The locked GCC 13 and CUDA 13 toolchains must also exist. Do not use
the old step-28320 FSQ checkpoint.

### Production index and campaign

The short production-path qualification must use rows copied from the frozen v4
campaign, not the historical CSV and not a newly interpreted index:

```text
Index version:
  chembl34-parent-isomeric-explicit-encodable-stereo-v4
Index structures:
  1,763,929
Index SHA256:
  dad7e67a62745b71065a9881614f860183be072d04b0ab54d80d90c11c54f91e

Campaign:
  /mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo
campaign.json SHA256:
  abdd7f7e039db0896a474090c7f42e57b75c87184754c7a20cd1f4cb3fb90630
```

The production campaign has 66 jobs, eight worker ranks, and 1,272,210,150 attempts.
Do not modify it. The production budgets are 10/100/800/1,000 attempts for strict
rotatable-bond tiers 0--2/3/4/5+.

## Phase 1: stage everything before requesting GPUs

Use the existing Firebird controller login through environment variables; do not put
the host, username, or private-key path in Git. A connection was verified from YSU on
2026-11-30. Recheck it before transfer:

```bash
export CASF_FIREBIRD_HOST='USER@FIREBIRD_HOST'
export CASF_FIREBIRD_IDENTITY='/absolute/path/to/firebird_ed25519'
ssh -o BatchMode=yes -o IdentitiesOnly=yes \
  -i "$CASF_FIREBIRD_IDENTITY" "$CASF_FIREBIRD_HOST" hostname
```

Stage under `/mnt/fs2/casf-chembl34`; never write into the controller's home directory.
The minimum staged inventory is:

```text
/mnt/fs2/casf-chembl34/repos/casf-benchmark
/mnt/fs2/casf-chembl34/final-generation/campaign
/mnt/fs2/casf-chembl34/final-generation/runtime-v22
/mnt/fs2/casf-chembl34/final-generation/qualification/v22-reference
/mnt/fs2/casf-chembl34/final-generation/qualification/v22-replay
```

Clone `origin/codex/final-generation`, verify the checked-out commit, and verify that
the pinned V22 commit is resolvable. Rsync the 67 MB production campaign with
`--partial --append-verify`. Also stage the frozen V22 `code-engine/`, resolved
configuration, source manifest, comparison script, and the 1.9 GB reference worker
results. Keeping the reference on Firebird makes the complete comparison local and is
small relative to the current filesystem capacity. Do not use the reference directory
as a replay output directory.

Verify the input, model, decoder, campaign, frozen payload, and reference-result
checksums after transfer. Then run:

```bash
cd /mnt/fs2/casf-chembl34/repos/casf-benchmark
git switch codex/final-generation
git pull --ff-only origin codex/final-generation
export CASF_REPO_ROOT="$PWD"
scripts/b200_final_generation/bootstrap_firebird.sh
```

Bootstrap must finish before a GPU job is submitted. Save a machine-readable staging
receipt with source commit, every required checksum, dependency versions, mount
identities, free bytes, and timestamp.

Recheck rather than trust the 2026-11-30 snapshot: `b200-4c` was idle with four B200s,
`/mnt/fs1` had about 210 GB available, and `/mnt/fs2` had about 494 GB available. The
eight-B200 nodes were down or not responding. A node being listed is not proof that it
is safe to use. Require `b200-4c` to be `idle`, no conflicting allocation, both mounts
to be real mounts, and storage to remain above the configured floors.

Start a dedicated YSU offload loop before any test of the new storage path. Use a
qualification run ID and durable destination separate from production. Confirm at
least 1 TB of durable free space before the eventual production launch.

## Phase 2: exact four-B200 V22 replay

This phase asks one question: does the frozen generator still reproduce V22 on the
available four-B200 machine?

Add a dedicated replay launcher/controller rather than editing historical files in
place. It must:

- request one node, four B200s, four tasks, one GPU per task, 16 CPU cores per task,
  and no tensor parallelism;
- target `b200-4c` without canceling or preempting another job;
- use the complete frozen V22 code payload and resolved settings;
- preserve seed base 20261127, attempt indices 0--999, rank slicing `rank::4`, BF16
  Qwen, FP32 CoordToken decoding, TF32, group size 2, 2,048 active sequences,
  4,096 batched tokens, 60% vLLM memory reservation, and prefix caching disabled;
- create a new immutable output root and run ID;
- retain all raw token IDs, statuses, seeds, attempt indices, and FP32 coordinates;
- retain all graph/SMILES/stereo/charge/explicit-H checks and native-source guards;
- refuse to run if any source, input, model, decoder, dependency, task-count, GPU, or
  mount identity differs from the contract.

Only output roots, run labels, timestamps, and Slurm identities may differ from the
frozen resolved configuration. Write an automated allowed-difference check. Do not
fabricate a historical deployment receipt or bypass a guard; create a new receipt for
the current staged payload and job.

Run CPU-only manifest/config validation first. Then submit one full replay of the
1,000 ligands. It is called a small job because it should take roughly eight minutes
on four B200s, but it is still the complete 1,000,000-attempt scientific replay.

The historical aggregate expected values are:

```text
attempts:          1,000,000
successes:           992,301
graph mismatches:      7,281
parse failures:          418
acceptance:           99.2301%
generation cold wall: 471.814 s
wall + metadata prep: 486.391 s
```

Timing is a diagnostic, not an exact equality gate. Investigate a material slowdown
(start with a 15% warning threshold), but never trade correctness for matching the
old wall clock.

Use `scripts/b200_throughput/compare_generated_tokens.py` or an equally strict tested
reader to compare every ligand and attempt against the frozen V22 workers. Require:

- 1,000 ligands and 1,000,000 attempt indices covered exactly once;
- identical topology ordering, per-attempt seeds, token offsets, and token IDs;
- identical statuses and aggregate failure counts;
- bitwise-equal FP32 coordinates for attempts with identical tokens/status `ok`;
- complete checksum validation on both reference and candidate files.

V22 previously repeated exactly across V19 and V22, including accepted coordinate
arrays, so exact equality is the intended gate. If token equality fails, stop and
diagnose versions, source hashes, seed assignment, scheduler settings, GPU visibility,
and input bytes. Do not rerun repeatedly until a favorable sample appears. If tokens
match but batched coordinates do not, run the scalar decoder audit on the same saved
codes. The historical scalar comparison had zero status mismatches and zero robust
handedness flips, p99 aligned RMSD 0.000368274 A, maximum component drift
0.013947845 A, and no output above the authorized 0.05 A bound.

Transfer the replay reports and results to durable YSU storage before removing any
Firebird copy. Record checksums and a verified transfer receipt.

## Phase 3: short qualification of the production wrapper

Passing the historical replay does not validate the new v4 campaign reader, dynamic
group sizes, hybrid SDF/Zarr/Parquet writer, dual-spool recovery, or rsync receipts.
Test those separately.

The production worker currently and intentionally requires an eight-rank campaign.
Do **not** make it accept the eight-rank production campaign in a four-rank job. Add a
separate, hashed `qwen_v22_4xb200_qualification.yaml` and a derived qualification
campaign with world size 4. It must copy exact rows from production jobs 0, 1, 3, and
14, retain every `ch34_...` ID, SMILES, strict-rotor count, budget, and source-row
checksum, and record the parent campaign hash. General code may validate world size
against the selected deployment config, but production YAML must remain fixed at 8
and the production `campaign.json` must remain byte-for-byte unchanged.
The four-rank campaign is disposable validation input. Its generated outputs must use
a qualification run ID and destination and must never be merged into, renamed as, or
counted toward the eight-GPU production dataset.

Use this balanced short panel per GPU:

| Tier | Source job | Ligands per rank | Attempts per ligand | Global attempts |
|---:|---:|---:|---:|---:|
| 0--2 rotors | 0 | 200 | 10 | 8,000 |
| 3 rotors | 1 | 20 | 100 | 8,000 |
| 4 rotors | 3 | 2 | 800 | 6,400 |
| 5+ rotors | 14 | 2 | 1,000 | 8,000 |
| **Total** | -- | **896 structures** | -- | **30,400** |

This exercises intended group sizes 200/20/2/2 without spending another million
attempts. Use all-token capture (`token_audit_modulus: 1`) only in the qualification
config so the stored token stream can be audited; production remains 1-in-10,000 for
successful attempts plus every failure. Use a unique run ID.

Require the short run to prove all of the following:

1. four ranks own four distinct B200s and cover the panel exactly once;
2. all four budgets and dynamic group sizes are correct;
3. every attempt is terminal: success plus failures equals the ligand budget;
4. every topology SDF retains atom order, bonds, formal charge, isotope and stereo;
5. Zarr coordinate offsets/counts reconstruct every successful conformer;
6. Parquet attempt, ensemble, failure and token indices cross-reference correctly;
7. shard checksums, atomic sealing, size bounds, and run manifests validate;
8. generated geometry is unminimized and no `AddHs`, top-up, or repair path ran;
9. a sealed shard is pulled to YSU, verified, receipted, and reclaimed;
10. resubmitting the same completed run ID performs zero new generation and reports
    `resumed_without_generation` from local or returned receipt evidence.

The first-spool policy normally chooses fs1. Run one additional tiny receipt/offload
test with a qualification-only config whose spool preference is fs2 first, then
restore the ordinary order. Do not force a production filesystem below its safety
floor merely to test fallback. An intentional crash is unnecessary unless the
receipt-based no-op replay exposes a recovery bug.

If a code defect appears, make the smallest local fix, add a regression test, commit
and push it, restage the exact new commit, and rerun only the failed gate. Never edit a
staged file without making the corresponding Git change and recording the new hash.

## Phase 4: completed readiness report and original stop

This gate and its original stop have already been completed. The user subsequently
authorized production continuation; do not stop the current work at this old gate.

Write a compact JSON report plus a readable Markdown summary. Store the full evidence
under durable YSU storage and commit only the small summary/pointers. Include:

- branch commit and dirty/clean status;
- staging receipt and every frozen checksum;
- Slurm job/step IDs and physical GPU UUIDs;
- V22 replay attempts, successes/failures, exact comparison counts, scalar audit if
  needed, wall time, throughput and minimum free VRAM;
- production-wrapper panel inventory and source-row hashes;
- per-tier group sizes, attempts, successes/failures and output bytes per attempt;
- fs1/fs2 free-space minima, shard inventory, transfer rate, receipt/reclaim proof,
  and durable destination free bytes;
- no-op resume evidence;
- tests run and exact pass/fail/skip counts;
- every deviation, unresolved warning, and estimated production disk/runtime.

Report `four_gpu_validation_passed` or `not_ready`, with reasons and remaining
eight-GPU hardware/storage prerequisites. Then hand the launch commands to the user.
The user will start the main campaign.

## Phase 5: agent-owned eight-GPU production continuation

All production jobs have now finished; see the latest verification checkpoint above.
The following launch instructions and original array **10615** are historical
provenance, not pending work. Do not repeat any submission below. For an actual
missing-output recovery, check GPU mapping and both shared mounts on each newly used node. Do not use
a four-GPU node for this eight-rank campaign or repartition the frozen campaign.

Before any recovery submission, verify again:

- branch commit and clean checkout;
- production campaign hash and all 66 job-file hashes;
- model, decoder, runtime and resolved-config hashes;
- YSU pull loop is running with the final run ID;
- both Firebird spools satisfy their floor plus concurrent-writer reserve;
- durable destination headroom and the remaining capacity gap are understood; the
  1 TB campaign reserve is recommended but currently unmet, and the live 64 GB
  transfer floor and source-spool floors must never be bypassed;
- no pilot environment override is set, especially
  `CASF_MAX_LIGANDS_PER_WORKER` and `CASF_PREFLIGHT_ONLY`;
- the existing production run's identity and completion evidence match, rather than
  choosing a new run ID for an ordinary retry.

The following command **has already been executed**, creating array 10615. It is
retained as submission provenance, not an instruction to submit it again. Any
necessary recovery must select only failed/incomplete job IDs and must not overlap
the original array's eight-GPU allocation. Use the **pinned** Firebird checkout,
without a `git pull`:

```bash
cd /mnt/fs2/casf-chembl34/repos/casf-benchmark
unset CASF_MAX_LIGANDS_PER_WORKER CASF_PREFLIGHT_ONLY CASF_JOB_ID
python3 scripts/b200_final_generation/submit.py \
  --repo "$PWD" \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-v4-final --jobs 1-65
```

This gives `%1` array concurrency. Continuously offload sealed shards and retry only
failed/incomplete tasks with the same run ID. Hold pending work when necessary to
avoid exhausting storage; resume when safe. Never delete a source shard without its
verified receipt. Model/parser failures remain recorded attempts, not top-up requests.
Do not claim completion until all shards are durable and the **full** coverage audit,
without `--jobs`, proves 1,763,929 unique structures and exactly 1,272,210,150 terminal
attempts. Record final successes/failures, output bytes, GPU time, tests, provenance,
and unresolved limitations in the committed report.

## Non-negotiable scientific rules

- Budgets count attempts, not accepted conformers; never top up failures.
- Use the supplied SMILES and IDs as-is; do not change protonation, tautomerism, or
  stereochemistry during generation.
- Set modern RDKit stereo perception and parse with `removeHs=False`.
- Never call `AddHs`; some input explicit hydrogens encode required stereochemistry.
- Do not minimize, optimize, rank by energy, repair, or select a lowest-energy output.
- Keep each `ch34_...` ID with every production attempt.
- LOQI is outside this campaign.
- The canonical generated geometry is the float32 Zarr coordinate slice joined by
  `attempts.parquet`; `topologies.sdf` stores the molecular connection table once and
  does not contain the repeated generated conformers.
