# Current paper: experiment code and evidence

For the data bundle, executable checks, and measured reproduction results, see
[Reproducing the current paper](reproduction/README.md).

Audited 14 December 2026 against [casf-benchmark-paper at aa2724b](https://github.com/YerevaNN/casf-benchmark-paper/tree/aa2724bcc6bb090c54c597e8f704e9e5395100b6).
Both the main manuscript and its shared Supporting Information were checked.

`current/` is a frozen reproduction snapshot, **not a second manuscript editing
location**. Edit prose in the canonical paper repository. This snapshot preserves
the active TeX/table definitions, 21 included figures, their compact numerical
inputs and analysis/rendering scripts with their existing relative layout.
Unused figure artwork and the excluded Pharmit/ATC48 paper archive were not
imported. Two numerical files under `figure-data/candidates/` are retained because
the current supporting analyses still read them. Some supporting source files describe older runs because they remain
inputs or execution evidence for current analyses.

Start with the table below; there is no need to navigate all archived files.
Package paths are in the benchmark repository. Evidence paths are under `current/`.
All imported bytes and origins are listed in [source-manifest.json](source-manifest.json).

| Experiment | Paper use | Main evidence directory |
|---|---|---|
| Panel selection and molecular identities | Methods; panel-selection appendix | [method-data/selection-audit](current/method-data/selection-audit/) |
| Geometric diversity, cluster occupancy and reference recovery | Tables 1–4; diversity/recovery figures | [results-data/three-dataset-tables](current/results-data/three-dataset-tables/) |
| Classical generation and torsion initialization | Methods; baseline rows in Tables 1–4 | [plinder22-data/independent-torsion](current/plinder22-data/independent-torsion/) |
| Energy analysis | Energy figure and supporting energy table | [results-data/plinder-energy](current/results-data/plinder-energy/) |
| Sampling budget and recovery | Two-target table/figure; continuous sampling figure | [results-data/plinder-sampling](current/results-data/plinder-sampling/) |
| Molecular size, flexibility, gains/losses and cohort composition | Main strata figure; supporting comparisons | [results-data/size-flexibility](current/results-data/size-flexibility/) |
| Per-molecule precision, recall, matching and validity | PLINDER table; supporting molecule/threshold figures | [plinder22-data](current/plinder22-data/) |
| Qwen size and representation comparison | Supporting aggregate and molecule-level figures | [results-data/qwen-size-representation](current/results-data/qwen-size-representation/) |
| Conformational landscapes | Staurosporine/actinonin figure | [results-data/conformer-landscapes](current/results-data/conformer-landscapes/) |
| Acetazolamide torsional analysis | Supporting torsional case study | [results-data/torsional-diversity](current/results-data/torsional-diversity/) |
| Pharmacophore queries and mixture allocation | Main allocation figure; supporting tables and query/grid figures | [results-data/cdpkit-pharmacophore-mixture](current/results-data/cdpkit-pharmacophore-mixture/) |
| Flexibility-adaptive sampling | Results summary; supporting policy/control/sensitivity tables | [results-data/casf-saturation-policy](current/results-data/casf-saturation-policy/) |
| Runtime optimization and large dataset production | Results cost/output summary; production appendix | [results-data/generation-production](current/results-data/generation-production/) |
| Training exclusions and tokenizer/model provenance | Methods and training appendix | [method-data/training-audit](current/method-data/training-audit/) |

The [machine-readable experiment map](experiments.json) gives the calculation
code, settings, evidence paths and remaining limitations for each row.

## What is preserved versus reproducible

Code and compact published results for every analysis above are now represented
on `paper-release`. Previously external landscape/torsion code is retained in
`source-snapshots/landscape/`, with its original paths and imports. The full pooled
landscape JSON is gzip-compressed without changing its contents. Four torsion
scripts and the pooled JSON match the hashes recorded by the manuscript evidence.
Current copies of the remaining landscape pipeline are preserved, but their
presence does not establish their exact generation-time revision.

The CASF seed repair sources are separately preserved under
`source-snapshots/benchmark/`; they are not installed as a silent change to the
benchmark generator. The primary PLINDER torsion implementation is already in
`src/casf_benchmark/generation/`.

Large reference/generation pools, weights and complete pairwise matrices are not
all in Git. The [experiment archive](../docs/EXPERIMENTS.md) preserves the detailed
CDPKit/budget/torsion outputs; production has its own data manifests. External
paths must be supplied before raw-coordinate recomputation. This is code and
evidence preservation, not certification of a portable end-to-end public release.

## Remaining gaps

- Upstream CASF ref archive source and complete PLINDER extraction/cleaning lineage.
- Exact executed configs, seeds, environments and weights for some benchmark generators.
- CDPKit query-construction source hashes differ from the preserved current engine.
- Training export-count/overlap questions already marked in the manuscript.
- Some original verifiers require paper-repository Git history or contain obsolete
  prose/table-order assertions. The Qwen verifier also encounters a pandas null-value
  comparison difference against the live database. These are recorded in `validation.json`.
  The missing torsional verifier was recovered from the other paper working copy
  and passes against this snapshot.
- Immutable public data downloads and a fully portable coordinate-to-result run.

The current paper's production snapshot predates the local December 12 full-LoQI
validation update. That newer report is not treated as a current-paper result or
used to alter the frozen production counts in this audit.

## Verification

Run `python scripts/verify_paper_release.py` from the repository root (NumPy and
pandas required for numerical checks). It verifies imported hashes, active TeX
includes/figures, experiment-map coverage, torsional numerical evidence, production
accounting and the current benchmark checkpoint identity. It reads files only.
See `validation.json` for the checks run during consolidation and their limitations.
The full package test suite passed: **813 passed, 13 skipped**. Five original
numerical/artifact verifiers passed, including the recovered torsional verifier;
the remaining original-verifier limitations are recorded individually.
No manuscript compilation or conformer generation is needed.
