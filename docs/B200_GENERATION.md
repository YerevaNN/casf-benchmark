# B200 generation: four parts

This is the entry point for the optimization and final-generation code. You do
not need to switch between experimental branches to find these components.

| Part | What it does | Start here |
| --- | --- | --- |
| Qwen optimization | Tests faster Qwen/CoordToken inference against saved outputs; V22 is the qualified million-attempt reference. | [V22 guide](b200_v22/README.txt), [optimization code](../scripts/b200_throughput/) |
| Qwen final generation | Plans the full molecular index, runs tiered attempts on B200s, writes output shards, resumes jobs and verifies transfers. | [Generation report](final_qwen_generation_reproducibility_report.md), [launchers](../scripts/b200_final_generation/), [storage and verification](../src/casf_benchmark/final_generation/) |
| LoQI optimization | Tests graph-operation changes, compilation, precision and batching. This is the compiled PyTorch campaign, not the custom engine used for most final outputs. | [Comparison of both campaigns](loqi_generation_reproducibility_report.md), [LoQI implementation](../src/casf_benchmark/pilot/loqi.py), [experiment configs](../deployment/configs/), [million-attempt launcher](../scripts/inference_firebird_loqi_million_benchmark.sbatch) |
| LoQI final generation | Uses the separately developed Triton/CUDA Graph engine for smaller molecules and a strict-FP32 implementation for the large-molecule complement. | [Production implementation](reproducibility/loqi_technical_appendix.md#6-production-implementation-and-launch), [exact runtime source archive](reproducibility/generation_runtime_sources.tar.gz), [source manifest](reproducibility/runtime_source_manifest.json) |

The reports explain how the runs were performed; they are not additional
generation implementations. The LoQI report covers two optimization campaigns
because both happened, but identifies which engine produced the final data.

## Structural validation after generation

The final-dataset validation workflow is in
[`src/casf_benchmark/validation/`](../src/casf_benchmark/validation/).
The [protocol and launch commands](generated_dataset_validation_protocol_v1.md)
describe the 16-check PoseBusters profile, storage normalization, restartable CPU
jobs, sidecar outputs and statistical summaries. The
[recorded results](generated_dataset_validation_results_2026-12-09.md) cover the
full Qwen campaign and only the LoQI subset with at least 128 total atoms.
That report is a dated execution record, not a live claim about transfer or job
status. It does not establish full-population LoQI validity.

The validation and statistics settings are frozen in
[`generated_conformer_validation_v1.yaml`](../src/casf_benchmark/config/generated_conformer_validation_v1.yaml)
and [`generated_conformer_statistics_v1.yaml`](../src/casf_benchmark/config/generated_conformer_statistics_v1.yaml).
This structural profile excludes the energy-ratio test and receptor checks;
it is separate from the CASF benchmark filtering protocol. Generation success,
structural validity among successful outputs, and valid yield among all attempts
have separate denominators.

Qwen validation reads the production coordinates in place and writes external
sidecars. LoQI's binary shards are normalized into a separate output tree.
Large validation outputs remain outside Git; the report records their paths and
checksum/receipt layout. Source identities for the imported implementation,
launchers, configs, tests and documents are in the
[validation source manifest](reproducibility/validation-source-manifest.json).
This preserves the local source snapshot; it does not prove that every source
file is identical to the version used during the recorded runs.

The Slurm launchers require this checkout's `.venv` and the `research_cpu`
partition. For local installation and tests, use the CPU environment below.
The report records the executed software versions; installing current compatible
dependencies is suitable for tests but does not reproduce that exact environment.

## Exact LoQI production code

The source archive contains the actual copied adapter, engine, kernels, configs,
planning, generation and verification files for both production parts:

```text
loqi/loqi-qwen10-lt128-v1/    smaller molecules
loqi/loqi-qwen10-ge128-v1/    large-molecule complement
loqi/base/                   pinned dependencies and environment
```

Inspect it without starting any job:

```bash
tar -tzf docs/reproducibility/generation_runtime_sources.tar.gz
```

Extract into a new directory to inspect or restore the recorded sources. The
archive also preserves external Qwen runtime/tokenizer files. It contains no
model weights or full generated dataset. All 78 payload files have identities
in `runtime_source_manifest.json`; that source record is part of reproduction.

Do not replace the final LoQI engine with the current compiled implementation
merely because both are called LoQI. Their arithmetic, batch handling and quality
checks differ. The reports preserve those limits.

## Environments and tests

The CPU analysis/test environment is separate from GPU inference:

```bash
python -m pip install -e '.[dev,production]'
pytest
```

Use a Python version supported by the production dependencies (the consolidation
checks use Python 3.13). [Locked inference environments](../envs/README.md) describe
the separate Qwen HF, Qwen vLLM and LoQI installations. Unit tests do not establish
B200 throughput or GPU numerical parity; those require the recorded qualification
workloads. No GPU jobs are launched by repository consolidation.

## Source selection

The [consolidated source manifest](reproducibility/consolidated-source-manifest.json)
records the exact Git revision and SHA-256 for every imported file:

- Qwen optimization/production: `6f2393449857237827a97e3758679603c20e0e0f`.
- Newer V22 identity-verification documentation: `3ce731392acc1db6149741595b83d12afa6b2ec0`.
- Compiled LoQI and inference deployment: `94d9af37d69654ae09da3a4c643749a73af5cf53`.
- Final LoQI runtime: exact per-file archive identities, rather than an inferred Git revision.

The production scheduler version is retained even where an older optimization
checkout differs. Two uncommitted throughput experiment edits remain in their
original working directory and are not silently promoted to production here.
Other paper analyses and their uncommitted changes are outside this consolidation.

The December 3 reports are dated execution records. Later transfer/validation
updates do not change the engine identity; consult the current dataset manifests
for present storage and validation status.

Consolidation validation: 723 tests passed and 13 were skipped on Python 3.13.
Existing ignored dashboard assets were linked for the dashboard wiring tests;
they are not newly bundled release data. All 422 imported files match their
recorded source hashes, and all 78 runtime-archive payloads match the archive
manifest. GPU execution and performance were not rerun.
