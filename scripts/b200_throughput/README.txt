Paper-pair B200 throughput pilot

This finite experiment uses one GPU on Firebird b200-4c. It keeps the other
jobs and their environments unchanged. The immutable training export is repaired
only in a derived pilot model directory. The decoder is the CASF release ending
1390b32, not the legacy FSQ decoder from the old server campaign.

prepare.py builds a checksummed offline deployment on YSU. launch.sbatch uses
existing shared dependencies and directs project caches, temporary files and logs
to shared storage. The shared-storage helper copy preserves account HOME.

campaign.py stops on the first infrastructure or required correctness failure:
  smoke_hf, smoke_vllm, hf_full, screens, candidate_full.
Mode B is unsupported by this offline vLLM worker and is skipped. Screens use the
same frozen 100 ligands, 1,000 attempts each: control, Mode A cap 2, Mode A cap 4.
Two full runs each use all 1,000 frozen ligands x 1,000 attempts. No 100M run.
Maximum with three screens and the shared smoke reserve: 2,301,024 attempts.

Sampling is explicit: temperature=1, top_p=1, top_k=50, 1,000-token limit,
stop ID 151672, and suppressed IDs 151929..151935. vLLM ignores the model's
separate default EOS, matching HF's explicit single stop ID, and masks the seven
suppressed IDs using the pinned engine's token-ID bad-word support. HF seeds
one ordinary generation call and records the batch seed for its output rows;
vLLM uses one independent recorded seed per attempt. HF and vLLM tokens need not
match each other. The vLLM scheduling modes must match the vLLM control exactly.

Each ligand has lossless compressed NPZ coordinates, token IDs, statuses, seeds
and attempt indices, plus a checksum receipt. Failed attempts retain their slots.
Raw token captures are incremental. Reservations are append-only and durable
BEFORE model calls. Failures remain charged. The script refuses duplicate calls
or overwriting completed results. It does not automatically restart or refill.
Saved partial IDs/receipts support explicit recovery without a fresh full run.

STATUS.json reports the active phase. A failed gate writes results/FAILED-*.json.
Only a successfully completed campaign writes REPORT.json and REPORT.txt.
Selection requires exact tokens/status/order and <=1e-4 angstrom coordinate
changes, at least 5% free device-wide memory, and >2% complete wall-time gain
with higher successful throughput. Otherwise retain the simpler validated mode.

Validation: pytest; validate_cpu.py (all 1,000 inputs and parser negative cases);
validate_pipeline.py (mocked GPU/model work, queue ordering/bounds and failures).
The CPU checks do not execute the neural decoder or sample Qwen continuations.
The actual GPU smoke gate checks scalar/batched decoder parity and full/tail
chunks using saved IDs. All sampled smoke continuations count in the same ledger.
