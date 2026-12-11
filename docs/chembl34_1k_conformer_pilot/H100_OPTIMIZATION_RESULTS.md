# H100 optimization results

Status: campaign in progress. Provisional candidates are identified below, but no
production winner has been selected because three-repetition stratified finalists,
prefix-cache proof, FSQ tolerance replay, and the mixed two-H100 run remain open.
This report separates correctness smoke evidence from throughput evidence so a
one-attempt run cannot be mistaken for a finalist.

## Frozen inputs

| Item | Value |
| --- | --- |
| Matrix-v1 benchmark commit | `bcd3d36e15bb60639b13c2a6f725d3024f6a3b13` |
| Matrix-v2 benchmark commit | `f52117a0abfb242d6ec3df476588739792de6e92` |
| Prefix/replay/BF16 queued commit (jobs 399396-399399) | `c43ce43c7ef71d31e90da9bfafc71db8713f2328` |
| Qwen layout and mixed-validation queued commit (jobs 399400-399401) | `65efba39ea7fd4fcf34fc9b0f84fc6ecfcb2e2fd` |
| LoQI scaling queued commit (job 399402) | `37c0b153b540e495d910b1c6b7a4c5b8ac0547d8` |
| Qwen finalist queued commit (job 399403) | `20639209c7ee95f709e9acd35f9e228e4bbfa721` |
| Frozen-stress memory queued commit (job 399405) | `0ccd681d7d2d0beb5f004505e17b0d754ca68a18` |
| Artifact manifest content hash | `db56e885b8367a1cfb4e6d2000292171e23756eedfd81212bb6c341d1cb2a72e` |
| Ceiling workload SHA-256 | `91154c9195a3472ebcfacaba6cbdabe06e0a005469b0578fac419ba6fccff0f2` |
| Tiered smoke workload SHA-256 | `ad2fb08a954af37592719ce2c66483156084a7ad76f384290eb47d2652d39cd9` |
| Qwen-HF lock SHA-256 | `2083c11674b9794c6df7a02963d3dc3bd452065ce8306d3449e1af31a41accfc` |
| Qwen-vLLM lock SHA-256 | `16cb2cdb8add8de601084ccd231aa8db64339a283de7d41f3677e78309707977` |
| LoQI lock SHA-256 | `f47cf0df114b207d704d89b4b87024555b40b1bb108c72fa75cafbe319b22f27` |

## Correctness smoke evidence

| Job/run | Method | Result | Relevant measured values |
| --- | --- | --- | --- |
| 399321 / `h100-qwen-hf-artifact-smoke-v1` | HF eager Qwen+FSQ | accepted correctness smoke, not a throughput winner | 1/1 valid; generation 9.3869 s; FSQ decode 0.1254 s; 74 output tokens; peak HBM 4,297,592,320 B; peak host RSS 4,448,755,712 B |
| 399326 / `h100-loqi-corrected-manifest-smoke-v2` | LoQI float32 eager | accepted correctness smoke, not a throughput winner | 1/1 valid; 25-step sample 1.9052 s; wall 1.9275 s; peak HBM 184,610,304 B; peak host RSS 1,884,839,936 B |
| 399342 / `h100-qwen-vllm-contract-smoke-v3` | vLLM Qwen+FSQ | accepted correctness smoke, not a throughput winner | 1/1 valid; cold load 98.2805 s; model generation 0.1820 s; FSQ decode 0.2872 s; end-to-end generation 0.4705 s; 74 output tokens |
| 399320 / original LoQI target 0 | LoQI | rejected | exposed an incorrect historical explicit-H descriptor; 0/1 valid. The descriptor and all frozen workloads were corrected before later evidence. |

## Rejected Qwen candidates

| Job | Candidate | Reason rejected |
| --- | --- | --- |
| 399327 | vLLM 0.34 token-ID smoke | vLLM offline mode omitted request metrics by default. The shard contained 0/1 valid attempts, so prefix reuse was not evidenced. |
| 399330 | vLLM 0.34 with request metrics enabled | pinned API field mismatch (`first_token_time` versus `first_token_ts`) produced 0/1 valid attempts. The smoke gate correctly returned nonzero and recorded the exception in shard timings. |

Both failures retained their scheduled attempt index. Neither is counted as a
successful model smoke or a throughput data point.

## Completed one-target screens

These screens are warm, single-repetition measurements and are not finalist
evidence. Rates include model generation, coordinate decoding and validation,
and immutable shard storage. Cold model load is recorded separately.

### Qwen, 192 continuations on the small/simple target at index 532

| Job | Engine and request shape | Valid | End-to-end s | Valid sets / node-s | Peak HBM | Disposition |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 399351 | vLLM, repeated requests sharing a prefix | 192/192 | 0.4638 | 413.99 | not available in this pre-instrumentation run | provisional leader; prefix-reuse proof remains open |
| 399352 | vLLM, one prompt with 192 outputs | 189/192 | 0.4844 | 390.19 | not available in this pre-instrumentation run | rejected at this screen: three FSQ decode exceptions and a lower valid-set rate |
| 399345 | HF eager, one prompt with 192 outputs | 192/192 | 2.5716 | 74.66 | 5,762,464,768 B | HF correctness baseline leader |
| 399344 | HF eager, repeated requests | 192/192 | 2.6854 | 71.50 | 5,762,463,744 B | loses to the HF one-prompt shape |
| 399347 | HF static/compiled, repeated requests | 192/192 | 8.0490 | 23.85 | 28,420,423,680 B | rejected: 68% lower rate and 4.9x HBM versus HF eager leader |
| 399346 | HF static/compiled, one prompt with 192 outputs | 192/192 | 37.4839 | 5.12 | 28,471,072,768 B | rejected: compilation path is much slower and uses substantially more HBM |

The repeated-request vLLM screen submitted 1,728 logical prompt tokens but
reported zero cached prompt tokens. The prompt itself contained only nine tokens,
which is insufficient to prove block-level reuse. This run establishes throughput
and correctness only. A longer-prompt screen with cache-capacity instrumentation
is required before automatic prefix caching is accepted.

### LoQI, 250 attempts on the median target at index 11

| Job | Reference batch / cap | Valid | End-to-end s | Valid sets / node-s | Peak HBM | Disposition |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 399343 | 512 / 2,048 | 250/250 | 17.5166 | 14.272 | 6,993,693,184 B | retained |
| 399348 | 768 / 2,048 | 250/250 | 17.5655 | 14.232 | 6,993,693,184 B | retained |
| 399349 | 1,024 / 2,048 | 250/250 | 17.5074 | 14.280 | 6,993,693,184 B | retained; 0.05% over 512 is not a meaningful win |

All three settings were fully valid and effectively tied in this one-target
screen. No reference-batch winner is selected until the stress targets and three
steady-state repetitions establish rate and memory headroom. Their empty
`effective_batch_sizes` report field was an instrumentation defect: warmup used
the same topology, and unchanged state was subtracted from the timed snapshot.
Commit `9f21f2fda` is the last pre-fix commit; later benchmark reports preserve the
actual per-topology effective batch and vLLM cache-capacity state.

Raw reports are under
`/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/benchmarks/h100_matrix_v1`.

## Matrix-v2 Qwen results

All rows below used target index 11 (30 heavy atoms, 61 total atoms, five
rotatable bonds), 750 scheduled method-local attempts, one warm repetition, raw
float32 FSQ coordinates, and immutable shard storage. Rates include generation,
FSQ decode, graph validation, checksums, compression, and writing.

| Job | Engine / shape / active / FSQ batch | Valid | End-to-end s | Valid sets / GPU-s | Bytes / attempt | Disposition |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 399379 | vLLM repeated / 256 / 128 | 597/750 | 4.2204 | 141.456 | 278.8 | provisional Qwen leader |
| 399380 | vLLM repeated / 512 / 256 | 597/750 | 4.7169 | 126.567 | 278.5 | rejected: 10.5% below active 256 |
| 399381 | vLLM repeated / 768 / 512 | 597/750 | 5.6355 | 105.936 | 278.5 | rejected: 25.1% below active 256 |
| 399391 | vLLM repeated / 1,024 / 512 | 597/750 | 5.6429 | 105.798 | 278.5 | rejected: no rate gain and approximately 50.0 GiB KV capacity reserved |
| 399390 | vLLM one prompt / 256 / 128 | 621/750 | 5.0177 | 123.761 | 285.0 | rejected as throughput leader; +3.2 validity points but 12.5% fewer valid sets/s |
| 399383 | HF eager one prompt / 256 / 128 | 651/750 | 36.2871 | 17.940 | 295.2 | correctness baseline, rejected for throughput |
| 399384 | HF eager repeated / 256 / 128 | 648/750 | 40.3227 | 16.070 | 294.1 | rejected: slower than HF one-prompt shape |
| 399385 | HF eager one prompt / 512 / 256 | 653/750 | 26.1257 | 24.995 | 296.6 | rejected for throughput |
| 399386 | HF eager one prompt / 768 / 512 | 658/750 | 13.6767 | 48.111 | 298.1 | HF leader, but vLLM active 256 is 2.94x faster |

The corresponding 192-attempt median-target screen gave 107.230 valid sets/s for
repeated requests and 117.402 for one-prompt-many-output. Request shape therefore
is not selected from a single small budget: the 750-attempt end-to-end rate is the
current production-relevant screen. All vLLM rows reported about 50 GiB of KV
capacity. These pre-`c43ce43c7` reports did not sample process-wide NVML HBM;
`c43ce43c7` adds that measurement and explicit seed-mode provenance.

The nine-token prompt still reported zero cached prompt tokens. Earlier
long/macrocycle attempts were invalid experiments: jobs 399355-399358 passed an
undeclared `batch_size` override, while 399387 used a stochastic failed attempt as
resident warmup. Job 399396 retries a long macrocycle prompt with known-good
warmup on the frozen evidence commit. It must report nonzero cached tokens before
prefix reuse is considered proven.

## Matrix-v2 LoQI results

All LoQI rows use 25 raw diffusion steps with explicit hydrogens and no AIMNet,
minimizer, iRMSD pruning, or energy filter.

| Job | Candidate | Target / effective batch | Valid | End-to-end s | Valid sets / GPU-s | Peak allocated HBM | Disposition |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 399364 | graph rebuild, eager FP32, ref 512 | median / 343 | 250/250 | 17.7339 | 14.097 | 6.51 GiB | baseline |
| 399365 | invariant reuse, compiled FP32, ref 512 | median / 343 | 250/250 | 35.4405 | 7.054 | 5.66 GiB | rejected: 50.0% slower than rebuild eager |
| 399366 | invariant reuse, CUDA graph FP32, ref 512 | median / 343 | 250/250 | 25.4729 | 9.814 | 5.64 GiB | rejected: 30.4% slower than rebuild eager |
| 399369 | invariant reuse, eager FP32, ref 512 | stress / 65 | 250/250 | 89.3800 | 2.797 | 9.00 GiB | retained stress leader |
| 399370 | invariant reuse, eager FP32, ref 1,024 | stress / 130 | 250/250 | 89.6115 | 2.790 | 17.48 GiB | rejected: no rate gain, 1.94x HBM |
| 399371 | invariant reuse, eager FP32, ref 1,536 | stress / 195 | 250/250 | 94.3808 | 2.649 | 26.13 GiB | rejected: slower and 2.90x HBM |
| 399372 | invariant reuse, eager FP32, cap 2,048 | small / 2,048 | 2,048/2,048 | 21.1322 | 96.914 | 7.37 GiB | cap demonstrated with headroom |

The earlier invariant-reuse/ref-512 median screen measured 14.272 valid sets/s,
1.2% above the rebuild result, but that single-run difference is not treated as a
scientific speedup. Reuse remains selected because graph identity and attempt
order tests pass, it removes repeated construction, and it does not regress the
stress result. The provisional LoQI configuration is eager float32, invariant
reuse, reference batch 512, and maximum batch 2,048.

Job 399368 rejected FP16 scientifically: warmup produced non-finite coordinates.
Job 399367 exposed a BF16-to-NumPy conversion defect rather than producing a
valid candidate; the conversion now explicitly returns float32, and job 399399
is the clean retry. Lower precision cannot win without finite-coordinate,
geometry, graph-validity, diversity, and downstream checks.

## FSQ saved-stream replay

Job 399388 replayed the same captured token stream and correctly rejected a zero
tolerance: scalar versus batch decoding differed by a maximum
`0.00010001659393310547`. This is not bitwise equivalence. Jobs 399392 and 399393
were invalid retries (shell mismatch and administrative cancellation). Job 399398
retries batches 128, 256, 512, and the full 750-stream batch with a declared
`2e-4` coordinate tolerance. Attempt order, graph status, and coordinate tolerance
must all pass.

Matrix-v2 reports and logs are under
`/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/benchmarks/h100_matrix_v2`
and `/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/logs/h100_matrix_v2`.

## Storage format comparison

The installed `benchmark-storage` command replayed identical H100-generated
attempt tables and float32 coordinate arrays through canonical streaming zlib
level 1 and comparison-only columnar NPZ. Each row is the median of three reads or
writes; the canonical write/compression/checksum values are the timings captured
during original immutable-shard construction.

| Method / target | Format | Bytes / attempt | Compression + write | Checksum | Decompression/read throughput | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen / 0011 | zlib `binary_v1` | 278.76 | 23.91 ms | 0.56 ms | 114.5 MB/s | retained |
| Qwen / 0011 | columnar NPZ | 275.24 | 17.23 ms combined | 0.75 ms | 79.5 MB/s | rejected: 1.3% smaller but bulk-memory writer and slower read |
| LoQI / 0031 | zlib `binary_v1` | 1,607.92 | 32.97 ms | 0.47 ms | 140.7 MB/s | retained |
| LoQI / 0031 | columnar NPZ | 1,577.37 | 26.85 ms combined | 1.19 ms | 101.4 MB/s | rejected: 1.9% smaller but bulk-memory writer and slower read |

Both NPZ reads reproduced all attempt fields and coordinates bitwise. The small
size reduction does not justify replacing the bounded incremental writer. Raw
reports are under
`/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/benchmarks/storage_v1`;
their SHA-256 values and the comparison payload hashes are recorded in
`deployment/benchmarks/storage_format_v1.summary.json`.

## Provisional candidates, not final winners

- Qwen: vLLM 0.34 BF16, repeated token-ID requests, active sequences 256,
  FSQ batch 128, and 70% engine memory utilization.
- LoQI: eager FP32, invariant graph reuse, reference batch 512, maximum batch
  2,048, and deterministic total-atom buckets.
- The launcher retains the historical five-Qwen/three-LoQI start until finalist
  evidence is frozen. The provisional tier projection below currently favors one
  Qwen and seven LoQI workers; neither is a measured GB200 split, and one-GPU
  GB200 retuning must replace both.

## Provisional tiered production projection

The full projection is outside Git at
`/mnt/weka/mbedrosian/data/chembl34_conformer_pilot/benchmarks/projections/h100_provisional_v1.json`
(SHA-256
`19f4db99e3c5af16d526fa264e22c53651edb0d38de925eda4f9a0e4b2712569`).
The compact committed summary is
`deployment/projections/h100_provisional_v1.summary.json`. It uses the materialized
primary tier counts (89 small/simple, 606 medium, 305 large/flexible) and measured
end-to-end attempt, success, and storage rates. Each tier/method rate is currently
one observation. Large/flexible Qwen has no completed tier-specific observation
and therefore uses the method-global median fallback from the small and medium
targets. These are planning bounds, not final projections.

| Population | Attempts | Qwen GPU-h | LoQI GPU-h | Output | 25% temporary margin | Provisional 8-GPU split / wall |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2,409,000 parents | 1,519,558,656 | 1,400.7 | 21,833.1 | 700.4 GB | 875.5 GB | 1 Qwen / 7 LoQI; 3,119.0 h |
| 3,565,748 topology states | 2,249,216,612 | 2,073.3 | 32,316.8 | 1.037 TB | 1.296 TB | 1 Qwen / 7 LoQI; 4,616.7 h |

At the projected aggregate write rate, a 3 GB offload batch fills in about
32,648 seconds (9.07 hours). The 1/7 split replaces the historical 5/3 estimate
only as a provisional H100 tier projection; it is not a measured GB200 allocation
and must be recomputed after the large-target Qwen result, three-repetition
finalists, and one-GPU-per-method GB200 retuning.

## Selection gates still open

- vLLM must demonstrate nonzero cached-prefix counters on a prompt long enough to
  span cache blocks. The corrected implementation has already produced valid
  decoded coordinates.
- Prefix-cache proof, tolerant saved-stream FSQ replay, and replicated versus
  split Qwen/FSQ two-GPU layout measurements are not complete. The checked-in
  layout harness compares concurrent sequential replicas, concurrent co-resident
  double-buffer workers, and pinned-host and direct-peer split candidates under
  one allocation.
- BF16 LoQI validation and independent two-GPU scaling are not complete. The
  checked-in scaling harness compares one standalone worker with two concurrent
  replicas on small, median, and stress targets in one allocation.
- Finalists require three steady-state repetitions on descriptor-stratified targets.
  The checked-in Qwen finalist launcher covers target indexes 532, 11, and 31 at
  both 192 and 750 continuations for sequential and double-buffer candidates.
- The separate frozen stress workload has not yet produced memory evidence. Job
  399405 measures its maximum-rotor target and 154-explicit-atom longest-prompt
  macrocycle with independently checksummed known-good warmup provenance.
- The mixed two-H100 restart/offload run and the 1,000-target ceiling pilot have
  not yet run.

Accordingly, final H100 winners, a measured GB200 split, and release readiness are
intentionally not stated here yet.

