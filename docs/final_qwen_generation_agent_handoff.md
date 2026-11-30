# Agent handoff: qualify Qwen V22 before final ChEMBL 34 generation

## Mission and authority

Prepare the Firebird system, reproduce the frozen Qwen V22 result on the same
1,000-ligand panel using the same four B200s, qualify the new final-generation wrapper
and storage path with short four-B200 runs, and report whether production is ready.
**Four GPUs are validation-only. The main generation always uses eight B200s and the
frozen eight-rank production campaign.** No output from a four-GPU qualification run
is part of the final dataset.

You are authorized to stage files, add the minimal replay/qualification code, submit
short four-B200 jobs, transfer their outputs, diagnose failures, and make and test
local fixes. **Do not submit the 1.272-billion-attempt production campaign.** Stop
after the qualification report and hand the final launch procedure to the user, who
will start the eight-GPU main phase. Do not interfere with another Slurm job or bring
a down node back into service.

The order is mandatory:

1. stage and verify every dependency;
2. replay the exact historical V22 1,000-ligand workload on four B200s;
3. compare the complete replay with the frozen V22 result;
4. run only the short tests needed to qualify the new campaign/storage/offload path;
5. write a gate report and stop for user review;
6. hand over the eight-B200 smoke-test and production commands for the user to run.

## Source-control discipline

Work on `codex/final-generation`, which is the dedicated branch for this campaign.
Start with a clean checkout and fast-forward it from `origin`; never work on `main`.
Record `git rev-parse HEAD` in every run manifest. If Firebird cannot authenticate to
GitHub, make a Git bundle on YSU and clone the bundle on Firebird so the checkout
still has real history. The exact V22 commit
`b83a5137c8769c7d250f616da323a4f8fc3282f2` must be present in the remote clone.

Commit and push small, reviewable checkpoints. A reasonable sequence is:

1. four-B200 replay/qualification scaffolding and tests;
2. replay comparison tooling and documentation;
3. fixes discovered by the short qualification runs;
4. final gate report and production runbook corrections.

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

## Phase 4: readiness report and mandatory stop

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

## Phase 5: user's eight-GPU production launch

The user starts this phase when an eight-B200 node is healthy and idle. An optional
tiny eight-rank smoke test through the unchanged production deployment can confirm
task/GPU mapping and shared mounts. Do not use a four-GPU node for an eight-rank campaign and
do not repartition the frozen production campaign.

Before submission, verify again:

- branch commit and clean checkout;
- production campaign hash and all 66 job-file hashes;
- model, decoder, runtime and resolved-config hashes;
- YSU pull loop is running with the final run ID;
- both Firebird spools satisfy their floor plus concurrent-writer reserve;
- at least 1 TB remains at the durable destination;
- no pilot environment override is set, especially
  `CASF_MAX_LIGANDS_PER_WORKER`;
- the production run ID has never been used.

Then follow `docs/final_qwen_generation_runbook.md`. Submit jobs 0--65 with `%1`
array concurrency, continuously offload sealed shards, and retry only failed array
tasks using the same run ID. Do not claim completion until the final coverage audit
proves 1,763,929 unique structures and exactly 1,272,210,150 terminal attempts.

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
