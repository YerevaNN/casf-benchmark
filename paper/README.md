# Reproducing the conformer library paper

This snapshot covers the [manuscript and Supporting Information at 0ca8451](https://github.com/YerevaNN/casf-benchmark-paper/tree/0ca845133de85247cca6130f80019ade5151d6f2/jcim-overleaf).
The paper repository is the editing source. The [main entry point](current/main.tex)
and [standalone SI](current/supporting-information.tex) here use the same inputs.

See the [generator records](../docs/paper-release/GENERATORS.md) for weights and
settings. A [raw-pool audit](reproduction/provenance/README.md) found an atom-order
issue affecting Qwen on ref. The frozen manuscript still reports the original runs.

Start with the [reproduction guide](reproduction/README.md) to check the numbers or
rebuild the figures. The [library guide](production/README.md) describes how the
production data were selected, generated, checked, combined and sampled.

## Where each result comes from

Figure and table numbers follow the compiled manuscript. Some scripts use earlier filenames.
The [experiment map](experiments.json) lists calculation and evidence paths for all 18 groups.

| Paper location | Analysis | Evidence and code |
| --- | --- | --- |
| Methods, S1–S3 tables | CASF core, PDBbind v2020 ref and PLINDER-22 selection | [Selection records](current/method-data/selection-audit/), [ref membership](current/method-data/selection-audit/ref-source/), [PLINDER reconstruction](current/method-data/selection-audit/plinder/) |
| Methods, Tables S4–S5 | Generators, preprocessing, training and exclusions | [Generation records](current/method-data/generation-records/), [training audit](current/method-data/training-audit/), [torsion baselines](current/plinder22-data/independent-torsion/) |
| Tables 1–2, S6–S8 and Figure 1 | Diversity, validity and bound structure recovery | [Panel summaries](current/results-data/three-dataset-tables/), [tables](current/results-data/library-design/), [scatter](current/results-data/diversity-combined/), [alignment checks](current/method-data/evaluation-settings/) |
| Figures 2 and S1 | MMFF94s energy dispersion | [Protocol and plots](current/results-data/plinder-energy/), [32 summaries](current/results-data/energy-summary.csv) |
| Figures 3–4 and S2 | Budget, molecular size, flexibility and paired changes in recovery | [Sampling](current/results-data/plinder-sampling/), [strata](current/results-data/size-flexibility/), [paired counts](current/appendix-data/) |
| Figures 5–6 and S3–S4 | Conformational landscapes, ligand coverage and precision, threshold and validity analyses | [Landscape](current/results-data/conformer-landscapes/), [paired comparison](current/appendix-data/), [distance matrices](reproduction/plinder-matrices/) |
| Figure S5 | Four Qwen v2 configurations | [Training settings, measurements and renderer](current/results-data/qwen-size-representation/) |
| Figures 7 and S6, Tables S9–S12 | CDPKit pharmacophore queries and mixture comparison | [Screening results](current/results-data/cdpkit-pharmacophore-mixture/), [Qwen completion](current/results-data/pharmacophore-query/pilot-qwen-topup-manifest.json), [analysis code](../src/casf_benchmark/analysis/plinder22_cdpkit.py) |
| Figure 8A–B, Tables S13–S14 | Budget selection on PDBbind ref and actual production budgets | [Policy and controls](current/results-data/casf-saturation-policy/), [budget comparison](current/tables/production-accounting.tex) |
| Table 3, Table S15, SI section S8 | ChEMBL34 selection, runtime, validation and coverage | [Index audit](current/results-data/generation-production/chembl34-index/), [B200 runs](../docs/B200_GENERATION.md), [validation](current/results-data/production-validation/) |
| Figure 8C, Figure S7, Table S16 | Cluster retention, generator contributions and controls on 600 structures | [Extraction and clustering](current/results-data/library-design/), [per-structure counts](current/results-data/library-design/data/figure-7.csv) |
| Figure 9 | Acetazolamide torsional families and recovery | [Figure and arrays](current/results-data/torsional-diversity/), [source archive](source-snapshots/landscape/) |
| Table S17 and release description | Supplemented 10% sample, shape, energies and stereochemical review | [Production records](production/), [release summary](current/results-data/production-validation/release-summary.json), [packaging](../src/casf_benchmark/validation/package_sample.py) |

## Scope of verification

[Source hashes](source-manifest.json) identify imported files, including several
archived plots required by the original verification scripts. Only the 16 active
figures are counted. [Validation results](validation.json) distinguish checks
performed on saved measurements from recomputation with external data.

The exact PDBbind subset is known. The reason for 212 additional omissions is
unknown. The PLINDER selection can be reconstructed from the indexed SDFs, though
the original downloader and cleaning program were unavailable. Some external
generator settings and checkpoint revisions remain unrecorded. FlowR uses the
processed ensembles described in Table S4. The [CDPKit replay](reproduction/provenance/README.md)
verified the query outputs despite different implementation hashes. The archived landscape source does
not establish every executed revision.

Git includes code, measurements, receipts, manifests and checksums. Large coordinate
pools, the training corpora and model weights remain external. Permanent public
download locations for the benchmark and both library sizes are still pending.
