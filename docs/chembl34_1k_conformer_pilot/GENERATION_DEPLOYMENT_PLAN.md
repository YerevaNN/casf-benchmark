# ChEMBL v34 mixed Qwen/LoQI generation deployment plan

Status: planning baseline before the two-H100 pilot.

The immediate objective is to use two 80 GB H100 GPUs to validate the complete
mixed-method generation system, not only the language-model forward pass. The
pilot must select the Qwen inference engine and GPU topology, optimize LoQI,
validate a configurable molecule-level generation budget, prove exact FSQ decoding,
measure storage and transfer behavior, and produce a portable release bundle. That
bundle must then be deployable quickly on a node with eight 180 GB GB200 GPUs,
where generation continues while completed data is returned to the home server
over SSH.

This file defines goals, requirements, available resources, phases, and acceptance
gates. Exact commands for the two-H100 pilot belong in a separate runbook after
this plan is accepted.

# Goal

## Scientific goal

Create a large, reproducible dataset of raw, non-minimized conformers from the
ChEMBL v34 chemical population used as the source for ChEMBL3D. The dataset is
intended to test tasks for which small or aggressively minimized conformer sets may
discard useful information.

The production candidate assigns each molecule a configurable total generation
budget. The default method split within that budget is 75 percent Qwen and 25
percent LoQI: a maximum-budget molecule receives 750 Qwen attempts and 250 LoQI
attempts. Smaller, simpler molecules receive fewer attempts through a frozen tier
policy, while larger or more flexible molecules retain the full 1,000-attempt total.

The Qwen path uses the 1.7B Qwen3 FSQ checkpoint. Qwen emits a discrete FSQ-aware
token stream; the matching tokenizer and FSQ neural decoder are required to turn
that stream into coordinates. The decoded coordinates are the generator output.
No MMFF, UFF, AIMNet, RMSD pruning, energy filtering, or post-generation
minimization is applied before archival.

## Engineering goal

Build one generation workflow that can:

- execute a statistically useful pilot on two H100 GPUs;
- compare co-located and split Qwen/FSQ-decoder GPU topologies;
- optimize both the Qwen/FSQ and LoQI inference paths;
- materialize a versioned per-molecule budget before either generator starts;
- reuse a ligand prompt KV prefix across its scheduled Qwen continuations;
- preserve every scheduled attempt and its status;
- write compact, restartable, checksummed shards without a global in-memory merge;
- be packaged and copied to a new GB200 node without relying on Weka paths;
- scale across eight GB200 GPUs without tensor parallelism unless the pilot proves a
  split topology is better;
- transfer completed shards to the home server continuously and safely; and
- resume generation and transfer after interruption without loss or duplication.

# Fixed data requirements

## Sampling unit

The generation contract is the number of scheduled attempts declared for a
`(topology_id, method)` pair in the materialized run manifest. Attempt indexes are
method-local and stable from zero through `method_attempts - 1`. A failed generation
is recorded at its original attempt index and is not silently replaced.

This is deliberately different from requesting a fixed number of valid conformers.
Changing to "refill until the quota is valid" would alter the sampled distribution
and requires a new budget-policy and run version.

## Tiered generation-budget contract

The tier policy is data, not generator logic. A versioned policy is evaluated once
against frozen molecular descriptors and writes these columns into the production
manifest:

- `budget_policy_version` and policy-file SHA-256;
- `generation_tier`;
- `total_attempts`;
- `qwen_attempts`; and
- `loqi_attempts`.

Qwen and LoQI consume those explicit counts. They must not independently infer a
tier from the molecule, and a resume must read the same materialized counts. The
policy uses only input descriptors, never generator success rates or generated
structures.

The default split is exact 3:1 arithmetic:

```text
qwen_attempts = 3 * (total_attempts / 4)
loqi_attempts = total_attempts / 4
```

Every allowed total is therefore divisible by four. The first policy to test is:

| Provisional tier | Starting descriptor rule | Total | Qwen | LoQI |
| --- | --- | ---: | ---: | ---: |
| Small/simple | heavy atoms <= 20 and rotatable bonds <= 3 | 256 | 192 | 64 |
| Medium | heavy atoms <= 35, rotatable bonds <= 8, and no macrocycle | 500 | 375 | 125 |
| Large/flexible | every other molecule | 1,000 | 750 | 250 |

These boundaries are pilot hypotheses, not frozen scientific conclusions. A
macrocycle or flexibility above a tier's limit promotes the molecule even when its
heavy-atom count is small. The pilot must report heavy-atom count, rotatable-bond
count, macrocycle status, and resulting tier together so that size is not silently
used as a proxy for conformational complexity. Additional promotion rules, such as
stereocenter count, require an explicit policy revision.

Before production, a dry run must report target counts and attempt counts by tier
and method, expected GPU-hours, expected bytes, and expected number of offload
batches. Shards are sized by expected attempts or bytes rather than a fixed number
of molecules because work per molecule now varies.

## Molecular identity

- The prompt is the frozen original isomeric topology SMILES.
- The topology identifier is
  `{group}|{mol_id}|{original_topology_smiles}`.
- A generated graph mismatch is retained as a failed attempt with a specific status.
- Atom order follows `Chem.MolFromSmiles(prompt)` for Qwen.
- The input manifest, not an inferred directory order, defines target order.
- No failed target is replaced by another molecule after selection.

## Reproducibility and provenance

Every result must be traceable to:

- selection version and input-manifest SHA-256;
- budget-policy version and SHA-256, tier, and declared per-method budget;
- topology ID, attempt index, and attempt seed;
- method, model checkpoint, tokenizer, and FSQ checkpoint hashes;
- source commit and environment lock;
- generation engine and version;
- batch, cache, sampling, and GPU-topology settings;
- GPU type and software versions; and
- shard and payload checksums.

The existing batching implementation is reproducible only with the same batch size
and attempt alignment. Engine or batch changes therefore require a distinct run ID.
Decoder equivalence should be tested by replaying the same saved token streams,
not by expecting two stochastic engines to sample identical streams.

## Stored records

The canonical record contains one row per scheduled attempt:

- topology ordinal;
- attempt index and seed;
- status and detailed failure code;
- coordinate offset and atom count when decoding succeeds; and
- raw float32 coordinates in prompt atom order.

SMILES and other molecule-level metadata are stored once per target, not once per
conformer. SDF is an inspection export, not the canonical storage format. Raw token
streams may be retained for failures and a fixed audit sample; retaining them for
every success is a separate storage decision.

# Population decision that must precede production

The frozen pilot samples ChEMBL3D enumerated topology states derived from ChEMBL
v34. It is not a sample of one row per ChEMBL parent compound.

| Population interpretation | Approximate size | Meaning |
| --- | ---: | --- |
| Structured ChEMBL v34 compounds | 2.409 million | Parent compound-level production target |
| Eligible ChEMBL3D enumerated states | 3,565,748 | Protonation and stereochemical states in the frozen topology index |

The engineering pilot is valid for either future scope, but the full-run manifest,
compute projection, and storage projection differ by about 48 percent. Production
must freeze one interpretation before copying the workload to the GB200 node.

# Existing resources

## Dedicated development worktree

| Resource | Location |
| --- | --- |
| Branch | `codex/chembl34-1k-conformer-pilot` |
| Worktree | `/mnt/weka/mbedrosian/code/casf-benchmark-chembl34-pilot` |
| Pilot documentation | `docs/chembl34_1k_conformer_pilot/` |
| Pilot package | `src/casf_benchmark/pilot/` |
| Generator launcher | `scripts/pilot_generate.py` and `scripts/pilot_generate.sbatch` |

The unrelated dirty `final-generation-pilot` checkout is not used for this work.

## Frozen pilot selection

| Resource | Value |
| --- | --- |
| Primary manifest | `data/pilot/chembl34_v1/manifest_primary.csv` |
| Primary targets | 1,000 |
| Smoke manifest | `data/pilot/chembl34_v1/manifest_smoke.csv` |
| Stress manifest | `data/pilot/chembl34_v1/manifest_stress.csv` |
| Index SHA-256 | `f0d5b8dadeb53c220ed95e6d8b1bc41aa85dd54286db37b78a67334af0109a06` |
| Primary-manifest SHA-256 | `beb14a4b1905a1c6642b38fab2afb7be1dba2304d74834371ec19d34d10bad6e` |

The primary set is a reproducible SHA-256-ranked sample. The stress set is separate
and must not be mixed into primary pilot statistics.

## Qwen and FSQ artifacts

| Artifact | Location | Size or identity |
| --- | --- | --- |
| Qwen 1.7B model | `/mnt/weka/fgeikyan/checkpoints/qwen3_06b/260620-0722-1ddf-qwen3_17b_fsq_bigdata_sft_6e/step-28320-hf` | 3.44 GB weights |
| Model weights SHA-256 | `model.safetensors` | `594caffb955112b39bf6cc580c2ae795db3e831fbc963206a90a3574040dec51` |
| FSQ tokenizer | `/mnt/weka/vtarasov/code/3DMolGen/src/molgen3D/training/tokenizers/Qwen3_tokenizer_fsq_4096` | about 17 MB |
| FSQ decoder | `/mnt/weka/fgeikyan/fsq/new_checkpoints/full_d1024_v4096_b128_lr0_0001_20260327_131937/last-v2.ckpt` | 2.42 GB |
| FSQ decoder SHA-256 | `last-v2.ckpt` | `270d4cab25f723662005163357f413338e2836c5ef08ae0a9aa3cca1d0c538ff` |
| External generation source | `/mnt/weka/vtarasov/code/3DMolGen/src` | tokenizer, inference, and FSQ decoding logic |

The minimum Qwen artifact transfer is therefore about 5.9 GB before the Python
environment or container. The complete 27 GB development checkout should not be
copied to the GB200 node.

## LoQI resources

The existing pilot also supports LoQI using:

- source: `/mnt/weka/mbedrosian/codex_dir/loqi`;
- checkpoint: `/mnt/weka/mbedrosian/codex_dir/loqi/data/loqi.ckpt`; and
- configuration: `/mnt/weka/mbedrosian/codex_dir/loqi/scripts/conf/loqi/loqi.yaml`.

LoQI is part of the frozen pilot infrastructure, but the current inference
implementation is only a baseline. The production candidate is the tiered 75/25
allocation, with at most 750 Qwen plus 250 LoQI attempts per target. Tier boundaries
and lower budgets remain provisional until the two-H100 pilot measures saturation,
quality, throughput, and storage.

## Existing implementation

The branch already provides:

- deterministic topology selection and manifests;
- stable attempt IDs and seeds;
- resident Qwen and LoQI workers;
- attempt-level success and failure preservation;
- raw, non-minimized coordinate output;
- immutable float32 shards with zlib level-1 compression;
- SHA-256 checks for attempt tables and coordinate payloads;
- `.partial` directories for interrupted writes;
- resumable shard selection;
- QC, diversity, and projection utilities; and
- tests for selection, storage, and analysis behavior.

The current Qwen worker still uses Hugging Face `generate`, compiles through the
historical loader when possible, repeats the full prompt for every continuation,
and calls the FSQ decoder once per conformer. These are pilot baselines, not the
expected final high-throughput implementation.

## Existing performance evidence

- Historical 1.7B H100 microbenchmark, one ligand by 1,000 attempts:
  53.10 conformers/s compiled versus 53.19 conformers/s eager.
- Mixing 100 ligands by 10 attempts reduced eager throughput to 33.78
  conformers/s because finished sequences waited for longer sequences.
- A historical end-to-end CASF run of the selected step-28320 checkpoint produced
  about 54 scheduled attempts/s including decoding and mismatch logging.
- A separate large FSQ run measured about 64.5 conformers/H100-second and remains a
  comparison baseline, not a guaranteed production rate.
- The frozen LoQI pilot configuration records 26.6 conformers/GPU-second as a
  historical comparison rate. It is a planning estimate until remeasured on the
  exact H100 and GB200 software stacks.

The detailed timing reports are under
`/mnt/weka/vtarasov/outputs/outputs/timing/`. Those breakdowns used uniform
serialization, so their postprocessing percentages do not substitute for an FSQ
decoder profile.

# Target execution architecture

The candidate steady-state flow is:

```text
frozen target manifest
    -> materialized tier and per-method attempt budgets
    -> pretokenized ligand prompt
    -> one Qwen prefill
    -> shared prefix KV cache
    -> manifest-declared independently seeded Qwen continuations
    -> custom tokenizer decodes generated token IDs
    -> FSQ strings parsed and grouped by topology
    -> batched FSQ neural decoding
    -> graph and coordinate validation
    -> immutable local shard
    -> checksum manifest
    -> resumable SSH transfer
    -> remote verification and receipt
    -> safe local deletion
```

The Qwen prompt prefix should include every deterministic token up to the first
sampled conformer token. Prefix KV blocks are then read-only and shared among the
scheduled branches. Generated suffix KV blocks remain independent.

For the selected Qwen configuration, a 39-token BF16 prompt duplicated 1,000 times
uses roughly 4.2 GiB of KV memory; the maximum production Qwen budget of 750 uses
about three quarters of that duplicated-prefix memory. True prefix sharing reduces
either case to one prompt copy. It can also remove up to about 18 percent of
token-level model work in the measured 39-prompt-token, 176-generation-token
example, although the wall-clock gain will be lower because prefill is more
efficient than autoregressive decoding.

# Phase 1 two-H100 pilot

## Purpose

The two-H100 pilot selects a production design and measures complete valid decoded
coordinates per node-second. It is not complete if it reports only model tokens/s.

The pilot proceeds from the 10-target smoke manifest, to the stress manifest, to
the full frozen 1,000-target primary manifest. The primary mixed run is a ceiling
pool: every target schedules 750 Qwen and 250 LoQI attempts, for 750,000 Qwen plus
250,000 LoQI attempts in total. Keeping the ceiling fixed during this scientific
calibration is necessary to test whether a lower tier would have discarded useful
samples from the molecules assigned to it.

For each method and mixed set, diversity and quality are computed over deterministic
nested prefixes corresponding to the provisional 256, 500, and 1,000 total budgets.
This permits all candidate tiers to be compared with the same molecule's 750/250
ceiling without regenerating samples. Production applies the selected lower budgets
after this comparison. A small descriptor-stratified subset may additionally
receive 1,000 attempts per method if the 750/250 ceiling curves have not approached
a plateau; those calibration outputs must use a separate run ID and must not be
mixed into primary throughput totals.

## Budget-policy implementation and experiment

The current launcher and attempt planner accept one global `n_attempts`. Before the
mixed pilot, extend them to consume the materialized `qwen_attempts` or
`loqi_attempts` value for each target. Preserve the fixed-count option as a simple
smoke-test override, but record that override in the run manifest.

Materialize two pilot workloads: the 750/250 ceiling manifest used for the full
scientific comparison, and a provisional tiered manifest used on smoke and stress
targets to test variable-count scheduling, resume, sharding, and projections. The
tiered integration test verifies the mechanism; the ceiling pool supplies the
evidence used to choose the production policy.

The policy itself belongs in a small versioned YAML configuration with ordered,
validated tier rules. The materialization command must reject gaps, overlapping
rules, negative counts, totals not divisible by four, and method counts that do not
sum to the declared total. A projection-only mode writes no conformers and reports
the complete workload before GPU time is requested.

Pilot analysis must compare each lower-budget prefix with the maximum available
prefix for the same molecule and method. At minimum, report valid-sample rate,
unique-conformer or cluster growth, coverage metrics used by the thesis, and the
marginal gain from the last budget increment, stratified by heavy atoms, rotatable
bonds, macrocycles, and tier. Freeze the tier policy only after documenting the
accepted loss relative to the maximum-budget prefix.

## Generation-engine experiment

Compare at least these Qwen paths:

| Candidate | Purpose |
| --- | --- |
| Hugging Face eager with dynamic KV | Correctness and historical baseline |
| Hugging Face static KV plus compiled forward | Fixed-shape compile experiment |
| vLLM BF16 with prefix caching | Primary continuous-batching candidate |

The current whole-model `torch.compile` call is not a favored candidate because it
showed no steady-state benefit. The static-cache experiment is separate and must
compile the forward path with fixed shapes.

For vLLM, compare one prompt with `n=qwen_attempts` against the same number of
identical `n=1` requests, first at 192 and then at 750 continuations. Both use the
custom prompt token IDs, `[/CONFORMER]` stop token ID 151672, detokenization
disabled in the engine, and automatic prefix caching enabled. The run must record
actual cached prompt tokens rather than assuming perfect reuse.

## H100 batch and concurrency experiment

Start with active sequence counts 256, 512, and 768. Test 1,024 only after
ligand-specific safe output limits and FSQ-decoder memory reservations are in
place. Keep the target's complete Qwen budget queued even when fewer sequences are
simultaneously active.

The pilot must measure:

- scheduled and successful attempts/s;
- generated tokens/s and output-length distribution;
- Qwen prefill and decode time;
- prefix-cache hit tokens and KV memory;
- tokenizer parsing time;
- FSQ neural decode time;
- graph-validation and storage time;
- peak memory on each GPU; and
- cold-start, warmup, and steady-state behavior.

## Two-GPU topology and copy experiment

The experiment must compare these node layouts:

### Replicated workers

Each H100 holds one Qwen model and one FSQ decoder. The target manifest is split
between GPUs. Tokenizer parsing happens on CPU and FSQ decoding is batched on the
same GPU that generated the token streams.

This is the default production candidate because it has no inter-GPU dependency
and should scale directly to eight GB200 replicas.

### Split generation and decoding

H100 0 holds Qwen and performs generation. H100 1 holds the FSQ decoder. Completed
token or FSQ-code batches move from GPU 0 to GPU 1; decoded coordinates move to
host storage. Test both direct peer transfer when supported and pinned-host staged
transfer.

Record transfer bytes, transfer time, overlap with generation, both GPU utilization
traces, and end-to-end valid coordinates/s. The split layout wins only if the gain
from overlapping Qwen and FSQ decoding exceeds the lost second Qwen replica and
transfer overhead.

### Co-resident double buffering

Each H100 holds both models. While one batch is in Qwen generation, a previously
completed batch may be FSQ-decoded through a separate stream if resources permit.
Compare this with simple sequential batched decoding. Concurrency is accepted only
when it improves node throughput without changing decoded coordinates.

## FSQ decoding experiment

The existing worker invokes `MolFSQModel.decode_text` once per attempt. Replace or
augment that baseline with grouped batch decoding:

- parse all successful FSQ strings for one topology;
- verify that their graph token sequences agree;
- stack their code vectors;
- call `decode_tokens_with_code_batch` at batch sizes 128, 256, 512, and 1,000; and
- compare decoded coordinates with the scalar path for identical saved token
  streams.

Decoder equality is a hard correctness gate. Batched decoding must preserve float32
coordinates within a declared tolerance, preferably bitwise when kernels permit.

## LoQI optimization experiment

LoQI is a first-class production path and receives its own optimization matrix. The
checkpoint remains resident, its raw 25-step diffusion output is archived, and no
energy minimization, RMSD pruning, or AIMNet stage is added. The experiment must
separate time spent in molecule preparation and `Chem.AddHs`, graph replication,
25-step sampling, coordinate extraction, validation, and shard writing.

LoQI capacity is currently determined by:

```text
effective_batch_size = floor(
    reference_batch_size * (reference_size / total_atom_count) ** 2
)
```

and then clipped to `max_batch_size`. This memory rule uses LoQI's explicit-H
`total_atom_count`, not heavy-atom count. Test `reference_batch_size` values 512,
768, and 1,024, with 1,536 added only when memory headroom is safe. Record the
effective batch selected for every molecule and test practical `max_batch_size`
caps through 2,048. Use deterministic total-atom-count buckets so repeated graph
shapes are stable enough for meaningful comparison.

For the repeated denoising path, benchmark eager execution against compilation and,
where fixed-shape buckets allow it, CUDA graphs. Also test reuse of invariant
molecule graph tensors across repeated attempts. Precision changes such as BF16 or
FP16 are separate candidates, not silent optimizations: they require a distinct run
ID and distributional checks against the current precision path for finite
coordinates, graph validity, geometry, diversity, and downstream benchmark
metrics.

Use the two H100s in three stages:

1. run independent LoQI batch configurations concurrently to reduce sweep time;
2. measure one identical LoQI configuration on both GPUs to confirm scaling and
   variance; and
3. simulate production with one Qwen worker and one LoQI worker consuming the same
   tiered manifest and writing separate method shards.

The mixed simulation must show that method-specific queues, restarts, and attempt
ranges remain disjoint. It must also measure whether either GPU becomes idle when
one method's queue finishes first.

The 75/25 sample ratio does not imply a 75/25 GPU allocation. At the historical
planning rates of about 54 Qwen and 26.6 LoQI attempts/s, one maximum-budget target
requires about 13.9 Qwen GPU-seconds and 9.4 LoQI GPU-seconds. That is approximately
60 percent of GPU work for Qwen and 40 percent for LoQI, suggesting a provisional
five-Qwen/three-LoQI split on eight equivalent GPUs. The GB200 measurements, not
this estimate, set the actual split. Workers must be reassignable between method
queues so that the node can drain the remaining work after one queue completes.

## Storage and transfer experiment

The existing canonical shard stores float32 coordinates and attempt records. The
pilot must measure actual bytes per attempt, bytes per success, compression ratio,
write throughput, read throughput, checksum time, and remote transfer throughput.
Storage and compute projections must sum the materialized per-target budgets rather
than multiplying the population by one global attempt count. Report projections by
tier and method so a policy change can be costed before regeneration.

Use immutable 1-5 GB transfer files or bundles. Even if one generation shard is
smaller, transfer several completed shards under one batch manifest rather than
rewriting them into one global data file.

The two-H100 pilot includes an interrupted-transfer drill:

1. complete and checksum local shards;
2. begin a resumable SSH transfer to a remote staging directory;
3. interrupt the connection;
4. resume without retransmitting completed data unnecessarily;
5. verify remote sizes and SHA-256 values;
6. write a remote receipt atomically; and
7. delete local files only after the receipt is verified.

## Pilot acceptance gates

The GB200 preparation phase cannot begin until all of the following hold:

- every scheduled primary attempt has exactly one status row;
- no duplicate `(method, topology_id, attempt_index)` keys exist;
- scalar and batched FSQ decoding pass the replay-equivalence test;
- the selected engine preserves the custom-tokenizer and stop-token contract;
- a two-H100 topology is selected using valid decoded coordinates/node-second;
- restart from completed shards produces no loss or duplication;
- the selected storage representation is readable independently of the generator;
- measured storage and compute projections exist for both candidate production
  populations;
- SSH interruption and resume has been demonstrated; and
- the versioned tier rules, exact per-tier budgets, and 75/25 method allocation are
  frozen from saturation and cost evidence; and
- the selected LoQI settings pass correctness checks and have measured end-to-end
  throughput on both H100s.

# Phase 2 portable GB200 release bundle

Prepare one immutable release directory before access to the GB200 node is granted.
It must contain:

- a source archive or Git bundle for the exact pilot branch commit;
- only the required `3DMolGen` source modules, not the full 27 GB checkout;
- the Qwen model directory;
- the FSQ tokenizer directory;
- the FSQ decoder checkpoint;
- the LoQI source, checkpoint, and resolved inference configuration;
- the frozen production and smoke manifests;
- the budget-policy file plus its materialized workload report;
- production configuration and launcher files;
- an environment lock and preferably an Apptainer/Singularity image compatible
  with the target CUDA driver;
- a one-GPU smoke test with expected structural results;
- an eight-GPU launcher template;
- transfer and recovery utilities;
- `SHA256SUMS` covering every immutable artifact; and
- a release manifest recording paths, sizes, hashes, and source commits.

Two deployment routes should be ready:

1. a container-first route for the fastest reproducible startup; and
2. a source plus locked-wheel route if the GB200 site cannot run the container.

The release must not contain symlinks to Weka-only paths. A local dry run should be
performed from an isolated temporary directory using only release-bundle contents.

# Phase 3 GB200 bring-up

The final node has eight GB200 GPUs with 180 GB of HBM each, or 1.44 TB aggregate
HBM. This is not one unified 1.44 TB allocation: each worker normally sees one
180 GB GPU.

Bring-up order:

1. copy and verify the release bundle;
2. record GPU topology, NVLink/P2P support, driver, CUDA, PyTorch, and engine
   versions;
3. run the one-GPU smoke test;
4. rerun the selected Qwen batch and prefix-cache grid on one GB200;
5. rerun the selected LoQI atom-count buckets and batch settings on one GB200;
6. validate the selected co-resident or split FSQ topology on two GB200s;
7. run one mixed Qwen/LoQI workload slice;
8. run an eight-GPU short shard test;
9. test SSH offload from the actual node; and
10. start production only after all output and transfer receipts validate.

The default full-node design is eight independent data-parallel workers, one per
GPU, divided between Qwen and LoQI queues according to measured GPU-seconds. The
starting estimate is five Qwen workers and three LoQI workers, with a controlled
method-role change allowed when one queue drains. Tensor parallelism is
inappropriate for a 1.7B model that fits easily on one GPU. If the two-H100 split
experiment wins decisively, the Qwen allocation may instead use generation/decoder
pairs or a measured shared decoder pool.

GB200 batch sizes must be retuned for both methods. For Qwen, the larger HBM permits
more active sequences, but throughput may saturate in the output projection or
sampler before memory is full. Candidate active counts are 512, 1,024, 1,536, and
2,048, subject to the safe per-ligand generation bound and reserved FSQ-decoder
memory. For LoQI, rerun the total-atom-count buckets because H100 capacity formulas
must not be extrapolated from aggregate GB200 HBM.

# Phase 4 production generation and continuous return

## Work assignment

- Materialize and checksum the tier and both method budgets before work assignment.
- Build separate Qwen and LoQI queues from that one frozen manifest.
- Give every worker disjoint `(method, topology_id, attempt_index)` ranges.
- Keep model, tokenizer, and decoder resident.
- Process one topology or a narrow length bucket at a time to preserve prefix and
  output-length locality.
- Size shards by expected attempts or bytes, not a fixed molecule count, and close
  them frequently enough that an interruption loses at most the current shard.
- Never merge all worker output in GPU memory, host memory, or one pickle.

## Local spool policy

Each worker writes `.partial` data and atomically closes immutable shards. A single
node-level transfer service monitors completed shards from every worker.

The local disk policy is:

- target immutable transfer objects of 1-5 GB;
- start a transfer batch when completed local data reaches about 70-80 GB;
- retain at least 20 GB or a measured two-shard margin for active writes;
- stop admitting new generation work before local usage reaches 100 GB;
- resume automatically when verified local files are removed; and
- never delete an incomplete or unacknowledged completed shard.

The exact watermarks are configuration values because the GB200 node's usable disk
capacity may differ from the nominal limit.

## SSH transfer protocol

For every transfer batch:

1. freeze a file list and SHA-256 manifest;
2. transfer with resumable rsync over SSH into a run-specific remote staging area;
3. reuse the SSH connection and avoid compression for already compressed payloads;
4. verify the remote batch manifest, file sizes, and SHA-256 values;
5. atomically rename or mark the remote batch complete;
6. write a signed or checksummed receipt back to the node; and
7. remove local completed shards only after receipt validation.

The transfer service is idempotent. Re-running it for the same batch must either
complete the same remote objects or report an explicit checksum conflict. Network
failure slows or pauses generation through backpressure but cannot corrupt the
attempt index.

## Monitoring

Record at least:

- attempts scheduled, completed, successful, and failed by reason;
- targets and attempts completed by tier and method;
- valid coordinate sets per GPU-second and node-second;
- Qwen and FSQ-decoder utilization and peak HBM;
- prefix-cache hit tokens and active sequence counts;
- local spool bytes and oldest untransferred shard age;
- transfer bytes/s, retry count, and remote verification lag;
- completed topology count, queue drain time by method, and estimated remaining
  GPU-seconds; and
- manifest/checksum failures.

The node must stop safely when the remote server is unavailable long enough to
consume local headroom.

# Phase 5 remote completion validation

The home server is the source of truth only after verification. Final validation
must:

- derive and enumerate every expected `(method, topology_id, attempt_index)` from
  the materialized per-method budgets;
- reject missing or duplicate keys;
- verify all shard and payload checksums;
- reproduce stored coordinates from a fixed token-stream audit sample;
- confirm atom counts, finite coordinates, and graph-status accounting;
- summarize failure reasons by molecular size and flexibility;
- verify observed attempt counts against tier and method totals;
- compare production descriptor distributions with the frozen population; and
- freeze a read-only release manifest for analysis.

# Main risks and controls

| Risk | Control |
| --- | --- |
| Parent-compound and enumerated-state populations are confused | Freeze the production unit and manifest before GB200 transfer |
| A size-only tier removes useful diversity from flexible small molecules | Include rotatable bonds and macrocycle promotion, then validate nested-prefix saturation by descriptor stratum |
| Qwen and LoQI infer different budgets | Materialize both counts once in the checksummed manifest; generators only consume them |
| The 75/25 attempt ratio is mistaken for a GPU ratio | Allocate workers from measured GPU-seconds and allow method queues to rebalance |
| Stock Qwen tokenizer is loaded accidentally | Validate token-ID parity and pin the custom tokenizer hash |
| vLLM changes stop or sampling behavior | Replay token contract tests and record engine version |
| Prefix cache is enabled but not actually hit | Record cached prompt tokens and compare cache-on/cache-off runs |
| FSQ decoding becomes the bottleneck | Batch by topology and compare co-resident versus split GPU layouts |
| LoQI graph construction or 25-step sampling becomes the bottleneck | Profile stages, bucket by total atom count, tune batch capacity, and test fixed-shape execution |
| vLLM reserves memory needed by the FSQ decoder | Reserve explicit decoder and activation headroom |
| A universal 1,000-token cap permits pathological stragglers | Derive and validate safe ligand-specific bounds before production |
| Batch-size changes alter stochastic samples | Use a new run ID and retain attempt-level provenance |
| Disk fills during network outage | Watermarks, bounded queues, and generation backpressure |
| SSH interruption creates ambiguous files | Remote staging, resume, checksum, atomic completion, and receipt |
| Monolithic merge exhausts memory or corrupts the run | Immutable independent shards and a manifest-only final index |

# Decisions to freeze before the detailed H100 runbook

1. Is the production unit the 2.409 million parent compounds or the 3,565,748
   enumerated topology states?
2. Are heavy-atom count, rotatable-bond count, and macrocycle promotion sufficient
   for the first tier policy, and what evidence threshold freezes its boundaries?
3. Are 256, 500, and 1,000 the accepted total tier budgets, each with the exact 3:1
   split, or should the pilot test a different lower-budget grid?
4. How large is the optional 1,000-attempt-per-method calibration subset if nested
   prefixes from the primary mixed run have not plateaued?
5. Are successful raw token/FSQ code streams stored for every attempt, for an audit
   sample only, or not after coordinate decoding?
6. What is the remote SSH destination, usable capacity, and expected network rate?
7. Can the GB200 site run Apptainer/Singularity, and what scheduler and CUDA driver
   does it provide?
8. Is the local-disk limit a strict 100 GB capacity or a requested transfer cadence?

# Next deliverable

After these decisions are answered, create
`docs/chembl34_1k_conformer_pilot/H100_PILOT_RUNBOOK.md`. It should contain exact
environment checks, two-GPU allocations, engine installation, cache and batch
matrix, tier-policy materialization and projections, Qwen and LoQI optimization
matrices, the mixed-worker simulation, FSQ replay tests, storage/transfer drills,
commands, expected artifacts, failure recovery, and the go/no-go report template.
