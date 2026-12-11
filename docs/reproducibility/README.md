# Generation report evidence, figures and runtime source capsule

These assets accompany the
[Qwen report](../final_qwen_generation_reproducibility_report.md) and
[LoQI report](../loqi_generation_reproducibility_report.md). Each report starts with
results, then links its complete implementation narrative:
[Qwen appendix](qwen_technical_appendix.md) and
[LoQI appendix](loqi_technical_appendix.md).

## Asset map

| Asset | Purpose and limits |
| --- | --- |
| `qwen_campaign_complete.json` | Parsed content of the final Qwen completion receipt; reformatted for the repository, not a byte-identical copy of the canonical file |
| `benchmark_data.json` | Selected measured Qwen milestones and recorded planning estimates, with original source paths/hashes |
| [LoQI observation snapshot](../loqi_generation_evidence/observed_statistics_20261203.json) | Observed native metadata, exact cited source/receipt hashes, accounting, final totals and a bounded reader check |
| `build_figures.py` | Generates four static figures in both SVG and PNG from those three JSON inputs |
| `figures/manifest.json` | Input and generated-image hashes plus plotting library versions |
| `generation_runtime_sources.tar.gz` | Small retained runtime source/tokenizer capsule; no weights, full inputs or coordinate payloads |
| `runtime_source_manifest.json` | Capsule member names, origins, sizes and SHA256 identities |
| `build_runtime_bundle.py` | Rebuilds that capsule from retained native source copies, local pinned Git objects and Qwen provenance |

The Qwen canonical receipt's original SHA256 is
`1c20af1de8c7b0fb7fe5be340437e4638ed38e8535e35106c0fa9c202d7ce209`;
that is **not** the hash of the reformatted repository JSON.
The full receipt and audit paths/hashes remain in the
[Qwen evidence table](qwen_technical_appendix.md#evidence-needed-to-verify-this-result).
These documentation assets do not replace or modify the immutable canonical
campaign evidence registry.

## Rebuild the figures without cluster access

The recorded plotting environment was Python 3.13, Matplotlib 3.10.8 and NumPy
2.2.6. No GPU, model, SSH connection or molecular dataset is needed:

```bash
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.8 --with numpy==2.2.6 \
  python docs/reproducibility/build_figures.py
```

Alternatively, activate an environment containing those libraries and run
`python docs/reproducibility/build_figures.py`. The script uses a noninteractive
backend, fixed SVG hash salt, no SVG creation date and the bundled DejaVu Sans
font. It rewrites only this directory's generated figures/manifest. SVGs are used
by the reports; PNG copies are provided for presentations and readers without SVG
support. Exact image bytes remain dependent on the plotting environment.

The script checks workload sizes and the 10:1 Qwen/LoQI total-attempt relationship.
The evidence and JSON files, not measurements inferred from bar lengths, are the
numerical source of truth.

## Timing, counting and uncertainty definitions

| Measure | Definition |
| --- | --- |
| Attempt | One scheduled model generation, whether or not the Qwen output later passes parsing/graph/finite-coordinate acceptance |
| Saved Qwen geometry | Accepted raw decoder output; not a physical-quality, uniqueness or energy claim |
| LoQI generation success | Saved finite-coordinate generation record under its own implementation contract; not the same acceptance test as Qwen |
| Allocated GPU-hours | Main Slurm allocation duration × actually allocated GPUs; child steps are not counted twice |
| Worker/generation time | Narrower timing boundaries reported separately; not interchangeable with allocation time |
| Payload bytes | Qwen sealed shard files or the three LoQI payload files per sealed shard; excludes models, caches, environments, logs and later analyses |
| Decimal GB / binary GiB | Bytes divided by 1,000,000,000 / 1,073,741,824 |
| LoQI bootstrap interval | Pilot ligand resampling uncertainty, not a production service-level guarantee |

The Qwen benchmark milestone figure uses the recorded per-row combined duration,
including metadata preparation where measured. Its production estimate assumed
ideal linear eight-GPU scaling, while actual production peaked at 16 GPUs. The
LoQI million figure uses allocation time for every bar, labels the original
quality-gate failure, and does not mix its 443 s worker makespan into a comparison
against a 1,482 s allocation. Each setting has one reported full benchmark:
these figures do not supply timing error bars or isolated-factor causal claims.

Neither production compute total is a complete research-project bill.
Neither dataset underwent global energy minimization or geometric deduplication.
Do not infer a controlled Qwen-versus-LoQI model-speed ranking from these figures.

## Runtime source capsule

Archive: [generation_runtime_sources.tar.gz](generation_runtime_sources.tar.gz)

- Size: **4,504,024 bytes**.
- SHA256: `540e0f98eaa0b9fb9da11b72458c2aef13d4b074f2e2c33ceb5248a61218cda2`.
- Members: **78 payload files plus `SOURCE_MANIFEST.json`**.
- Manifest: [runtime_source_manifest.json](runtime_source_manifest.json), also inside the archive.

The archive retains:

- Both LoQI population parts' observed adapters, engines, kernels, configuration,
  planner/generator/verifier and submission/handoff files. Hashes are checked
  against the observation snapshot before copying.
- The pilot reader/writer, graph preprocessing and LoQI environment lock from
  `2b4861c38c1a364fcd9045f2ca44e0d4c3bfa84d`.
- The nine-file external Qwen Molgen runtime and 13 small model/tokenizer metadata
  files from the final run's preserved provenance.

This closes a source-availability gap: the winning LoQI implementation lived in
external run-local copies and is not identified by a Git checkout or YAML label
alone. The capsule preserves the **observed retained copies**, not cryptographic
proof of which bytes every historical GPU process executed. It does not include
every failed optimization trial or make the historical quality gates equivalent.

The capsule **does not contain** model/FSQ-decoder weights, LoQI priors, a virtual
environment, SSH keys, full molecular input/task plans, generated coordinates or
a ready-to-run scheduler installation. Weight/config/prior hashes, exact input
identities, machine paths, launch requirements and numerical qualifications are
specified in the appendices. Obtain those assets separately with appropriate
access. Full Git history is also needed for the pinned Qwen V22 export/bootstrap;
the capsule is not a replacement for the repository.

### Inspect or extract safely

First verify the archive hash and list its members:

```bash
sha256sum docs/reproducibility/generation_runtime_sources.tar.gz
tar -tzf docs/reproducibility/generation_runtime_sources.tar.gz
```

Extract only to a **new empty directory**, not over an active checkout, environment
or completed campaign. Compare each extracted payload's bytes and SHA256 with
`SOURCE_MANIFEST.json`. All bundled members are regular files with relative
paths and no parent traversal. The external and embedded manifests are identical.
No installation, network request or model execution occurs merely by inspecting
the archive.

### Rebuild the capsule from authoritative retained sources

This optional step needs read-only access to the original source host, the local
Git object above, and the Qwen final-run provenance directory. It is not required
to read the reports, regenerate figures or inspect the already checked-in capsule.

```bash
python docs/reproducibility/build_runtime_bundle.py \
  --host USER@SOURCE_HOST \
  --identity /absolute/path/to/ssh_key \
  --qwen-provenance /absolute/path/to/final-run/provenance
```

The script reads only the exact LoQI files enumerated in the observation snapshot
(excluding the large task plans), rejects changed hashes, exports the named pilot
source from Git, and packages small Qwen source/metadata files. Every source member
and the complete member set must match the published source manifest; a missing
Qwen provenance directory or changed file fails the rebuild. It writes only the
local capsule and its manifest. Native campaign outputs and canonical evidence
are not modified. The SSH identity file is passed to SSH, never read into the
archive. Do not commit private keys or model weights.

## Reproduction prerequisites and boundaries

Use a **new** checkout, run identity and output destination. Follow the full
appendix procedures rather than treating these plotting scripts as generation
entry points. Verify model/input hashes; restore the matching interpreter,
package lock, decoder/runtime code and any external kernels; then qualify the
hardware and numerical behavior before submitting work.

For Qwen, retain the modern stereo perception and no-`AddHs`/no-hydrogen-removal
contract. For LoQI, retain its separate canonicalization, all-H graph and atom
ordering, 25 diffusion steps, precision variant and batch/seed construction.
A shared resolved ID does not imply matching coordinate row order.

For transfer claims, require destination-side coverage/checksum receipts.
The Qwen YSU copy has complete final proof; the LoQI smaller-molecule YSU offload
has not been established by this report. The LoQI metadata inventory and reader
spot-check were not a fresh full-payload re-audit.

## Documentation publication checks

Checks on 3 December 2026 preserved both complete original report bodies in their
appendices, validated 69 local file/heading links, reconciled tier counts and
LoQI GPU-time integrals, and verified every capsule member hash and safe relative
path. The four figures regenerated byte-identically in the recorded plotting
environment. The source capsule contains no model-weight or private-key blobs.

The focused final-generation/scheduler suite passed **87 tests**. The full suite
returned **546 passed, 1 skipped, 2 failed**. Both failures were the already-recorded
missing bundled dashboard SQLite asset/table checks in
`tests/test_standalone_wiring.py`, unrelated to this documentation. Only the
zero-byte SQLite file created by that test was removed; no user database changed.

These checks validate the documentation assets and existing code tests, not a
new inference replay or a new full molecular-coordinate audit.
