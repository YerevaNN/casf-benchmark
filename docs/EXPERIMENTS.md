# Experiment workspace

For the exact experiments included in the current manuscript and appendix, use
the [current-paper map](../paper/README.md). This guide also preserves experiments
that are not selected for the paper.

This is the entry point for the consolidated pharmacophore, sampling-budget and
independent-torsion work. Inclusion preserves an experiment; it does not select
it for the paper or change the final dataset recipe. FlowR treatment, the final
mixture and dataset filtering remain separate decisions.

## Find an experiment

| Experiment | Code and settings | Saved results |
| --- | --- | --- |
| CDPKit PLINDER-22 | `analysis/plinder22_cdpkit.py`, `cli/cdpkit_plinder22_exploration.py`; `config/pharmacophore_exploration_plinder22.yaml` | [Report](../data/results/cdpkit_plinder22_exploration_v1/REPORT.md), [summary tables](../data/results/cdpkit_plinder22_exploration_v1/tables/) and figures; all detailed outputs in the archive below |
| CDPKit ATC48 | `cli/cdpkit_atc48_exploration.py`, shared CDPKit engine; `config/pharmacophore_exploration_atc48.yaml` | [Report](../data/results/cdpkit_atc48_exploration_v1/REPORT.md), [summary tables](../data/results/cdpkit_atc48_exploration_v1/tables/) and figures; complete detailed outputs in the archive |
| Recovery-based budget rules | `cli/analyze_conformer_budget_policy.py`, `cli/analyze_conformer_budget_retention.py`; corresponding YAML configs | `data/results/conformer_budget_heuristic_v1/`, `conformer_budget_retention_v1/`, `conformer_budget_retention_raw_v1/` and `conformer_budget_retention_raw_v2/` |
| Geometric novelty and saturation | `scripts/analyze_casf_geometric_saturation.py`, `analyze_casf_saturation_parameter_sensitivity.py`, `analyze_casf_saturation_coverage_sensitivity.py` | `data/results/casf_geometric_saturation_v1/`, `casf_geometric_saturation_v2/`, `casf_geometric_saturation_parameter_sensitivity_v1/` |
| Qwen / LoQI / 90:10 source policies | `scripts/analyze_casf_saturation_source_policies.py` | [step47023 outputs](../data/results/casf_geometric_saturation_source_policies_v1/) and [step41054 outputs](../data/results/casf_geometric_saturation_step41054/), kept separately |
| Independent PLINDER torsion | `generation/plinder_independent_torsion.py`, `scripts/run_plinder_independent_torsion.py`, Slurm launcher, `tests/test_plinder_independent_torsion.py` | [Raw metrics](../data/results/plinder_panel/torsion_independent_raw_druglike/), [minimized metrics](../data/results/plinder_panel/torsion_independent_minimized_druglike/), [execution evidence](experiments/independent-torsion/evidence/); generated pools in the archive |

Package paths above are relative to `src/casf_benchmark/`. The two budget families
answer different questions: preserving experimental-reference recovery versus
reducing marginal geometric novelty. They are not interchangeable versions of
one calculation. Metadata records the actual checkpoint, thresholds, sampling
order and source roots for each run.

The independent torsion baseline starts from one ETKDGv3 geometry built from
isomeric SMILES. It samples raw and minimized pools separately. It does not use
an experimental conformation as its starting coordinates. The shared generation
primitives remain in `generation/conformer_sets.py`; the source snapshot used
for the recorded results is also retained with the execution evidence.

The prior pharmacophore/recipe workflows and LigandScout preparation helpers
are retained because they supply inputs, utilities and comparison experiments.
`docs/pharmacophore_pilot/` describes those workflows. Their findings should not
be substituted for the CDPKit reports. A compact CDPKit presentation snapshot
is preserved under `docs/experiments/cdpkit-presentation-snapshot/`; its scripts
retain manuscript-relative paths and are archival, not standalone rendering
commands in this checkout. No manuscript files were changed.

## Complete local results archive

The verified snapshot is at:

```
/mnt/weka/mbedrosian/release-artifacts/casf-benchmark/experiments-2026-12-11/
```

It contains both complete CDPKit output trees, including databases, features,
queries, sampled candidate identities, screening matrices, diversity data,
per-molecule/per-query tables, execution receipts and the original CDPKit wheel.
It also contains budget results, recipe experiment variants, supporting
pharmacophore outputs, prepared input/audit records, the independent torsion
pools and the cleaned PLINDER reference SDFs. Imported source snapshots are
included alongside the data.

The [archive record](experiments/artifact-archive.json) gives its size and scope.
The [file inventory](experiments/artifact-files.csv) records each relative path,
original source, size and SHA-256. Source and copied bytes were compared during
creation. The root `COMPLETE` marker describes snapshot completeness, not
scientific success of every experiment. Check stored bytes with:

```bash
cd /mnt/weka/mbedrosian/release-artifacts/casf-benchmark/experiments-2026-12-11
sha256sum -c checksums.sha256
```

All selected result files are preserved, including partial/retry records where
present. Python bytecode and the large rebuildable Pharmit search indexes are
excluded; their original directories remain intact. CDPKit databases are
included. This is a local archive, not a public download or a claim that all
external model weights, tools and CASF source ensembles are bundled. Git holds
the code, reports, compact tables and selected figures; detailed outputs remain
in this archive. No original data was deleted or modified.

## Run and inspect

Install the CPU dependencies in an isolated environment:

```bash
python -m pip install -e '.[dev]'
pytest
python -m casf_benchmark.cli.cdpkit_plinder22_exploration --help
python -m casf_benchmark.cli.cdpkit_atc48_exploration --help
python scripts/analyze_casf_saturation_source_policies.py --help
python scripts/run_plinder_independent_torsion.py --help
```

CDPKit is pinned to 1.3.0. The recorded CDPKit runs used Python 3.10 and the wheel
archived with their installation receipts. Consolidation tests used Python 3.13,
CDPKit 1.3.0 and Gemmi 0.7.5. This checks the imported implementation, not numerical
parity of an entire rerun under a different environment.

Frozen YAMLs and execution records retain their original cluster paths and
hashes. For a new run, copy a config, point its inputs at available data, and
choose a **new output directory**. CDPKit stage order is inventory, references,
queries, databases, validate, screens, diversities, summarize. Its loader also
checks the study/output name, so preserve the study directory basename when
changing its parent. The budget scripts accept explicit input/output paths or
a config. Slurm files retain the cluster assumptions of the executed jobs.
Do not run their defaults merely to browse archived results.

PLINDER scoring reads its run catalog and supports a generation-results root;
the imported catalog retains original machine paths. Set the appropriate paths
before using the generation/scoring launchers. The imported scoring code also
honors forced RMSD refreshes and invalidates caches older than a source pickle.
This consolidation did not rescore production pools or publish a new dashboard.

## Provenance and remaining gaps

[Source manifest](reproducibility/experiment-source-manifest.json) records the
imported bytes and origins. Budget code was recovered from the existing GitHub
saturation history; current local code and tests were preserved for CDPKit and
torsion. Original report text and experiment settings were not rewritten to fit
a paper story.

The PLINDER CDPKit query-construction manifest records implementation hashes
that differ from the current local engine and CLI. Both the manifest and source
snapshot are retained. This is an unresolved executed-source lineage gap, not
proof that the saved results are incorrect. Do not label this snapshot the exact
query-construction revision without recovering it or checking output parity.

The step41054 budget run used an explicit `--qwen-root` override. The script's
older default and the step47023 outputs remain preserved as a separate variant.
The exact override is in the step41054 README and metadata.

Validation: 813 tests passed, 13 skipped. Native CDPKit tests cover duplicate
records, exact hits, rigid transformations and tolerance boundaries; torsion
tests check independence from experimental coordinates. Saved result bytes and
source hashes were checked. Full scientific experiments were not rerun, and no
claim of complete path portability or full result regeneration is made here.
