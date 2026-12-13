# Paper release: what to keep and how to assemble it

**Current status (14 December 2026):** use the [current-paper experiment map](../../paper/README.md).
It covers the main text and appendix at manuscript revision `aa2724b`, including
the runtime/production additions and the relocated supporting analyses. The
inventory below is retained as the initial audit; its untracked/missing labels
are not the current release status.

This is the working release inventory, audited on 11 December 2026. It maps the
**currently included manuscript content**, including Supporting Information, to
calculation code and data. It is not a claim that this branch is ready for release.

`paper-release` is a normal branch from GitHub `main` at
`02976ef7343ad4dc1ca2b2a9ba7a6e0dadb4b794`. The research checkout and its uncommitted
files remain untouched. No files were deleted. The manuscript audited here is
`YerevaNN/casf-benchmark-paper` at
`2826be9` (`jcim-overleaf/acs-template.tex`, its included Results, Discussion, Methods,
and shared supporting content). Figure numbers below describe that snapshot.

## Experiment consolidation status

The CDPKit PLINDER-22 and ATC48 experiments, prerequisite pharmacophore/recipe
workflows, budget-analysis variants and independent PLINDER torsion code are now
committed on `main` and `paper-release`, with configs, tests, reports and compact
results. The [experiment guide](../EXPERIMENTS.md) is the current entry point.
A checksummed 10.7 GB local archive preserves the detailed results and supporting
inputs. No experiment was selected for the manuscript, no production recipe was
changed, and no scientific experiment was rerun.

The inventory below predates this consolidation: its descriptions of these files
as untracked or absent describe the original source checkout, not current release
coverage. Source snapshots and result archives are preserved, but the CDPKit
executed-source hash gap and remaining external-input/path-portability work are
still explicit in the guide. Validation passed 813 tests with 13 skipped.

## Release scope

The public workflow should be:

**Download the frozen benchmark inputs and generated ensembles → run the analyses
→ obtain per-molecule results → reproduce paper tables and figures.**

Readers should not need to run the dashboard to calculate a metric. The dashboard
is a useful viewer of the same results, not a required scientific processing step.
Likewise, reproducing our evaluations from released conformers should not require
installing every external generator.

Keep the existing Python package layout. Add the missing paper calculations and
their tests to it, and provide a small set of documented commands. Do not introduce
a new workflow framework. The release has three practical components:

1. Analysis code, small configs/manifests, tests, and figure/table scripts in Git.
2. A versioned benchmark data download: references, exact evaluated ensembles,
   validity masks, candidate identities, and results.
3. The new large conformer dataset, distributed separately with its own manifest.

External generation is documented in [GENERATORS.md](GENERATORS.md). Our adapters,
local modifications, decoding and postprocessing are part of our procedure and
must be preserved even if upstream inference is not a supported release command.

## Which calculations appear in the paper?

Paths beginning `src/`, `scripts/`, `docs/` below refer to the benchmark repository.
`P/` means `casf-benchmark-paper/jcim-overleaf/`. `V/` means the separate source
directory `/mnt/weka/vtarasov/code/casf-benchmark/`. The CSV alongside this document
records individual file locations, Git status, and file hashes. A tracked file is
not automatically the exact revision used for a calculation.

| Study component | Paper use | Calculation code to retain | Published-result and rendering inputs | Release action |
| --- | --- | --- | --- | --- |
| CASF–ChEMBL matching and panel selection | Methods; core94/ref1044; SI selection tables | `cli/match_casf16_chembl3d.py`, `chembl3d/identity.py`, `chembl3d/loader.py`, `analysis/ref_dedup.py` under `src/casf_benchmark/`; `scripts/publish_ref_dedup_dashboard.py` | `P/method-data/selection-audit/`, `P/results-data/ref-panel/`; exact mapping and ref selection CSV/JSON | Keep frozen selections, identity rules and original coordinates; resolve the ref archive source TODO. |
| PLINDER panel construction | Methods; 22 molecules, 1,067 reference conformers; SI identities/statistics | Selection/cleaning evidence under `P/method-data/selection-audit/plinder/`; `docs/plinder22_audit/`, `docs/plinder23_audit/`; `P/plinder22-data/build_inventory.py` | `P/method-data/plinder22-molecules.csv`, `P/plinder22-data/reference-records.csv`; final cleaned SDFs | Freeze exact reference SDFs and native-complex mapping. The complete cleaning procedure is not yet established by the current tracked pipeline. Do not present audit scripts as proof of that missing procedure. |
| Classical generation and common candidate processing | Methods; RDKit and torsion rows; validity/retention SI | `generation/conformer_sets.py`, `generation/normalizer.py`, `generation/plinder_independent_torsion.py`; `scripts/run_baseline_druglike.py`, `scripts/run_plinder_independent_torsion.py` | `P/plinder22-data/independent-torsion/`, `minimized-runs/`; CASF torsion seed manifest | Independent torsion code is untracked in the research checkout but archived in the paper. Preserve panel-specific seeds, separately sampled torsion raw/minimized pools and paired PLINDER RDKit minimization. |
| Geometric diversity and cluster occupancy | Table 1; Figures 1–3; mixture diversity | `analysis/metrics.py`, `cli/analyze_conformer_sets.py`, `analysis/plinder_panel.py`, `cli/analyze_plinder.py` | `P/results-data/three-dataset-tables/`, `diversity-combined/`; underlying per-molecule cluster results | Mostly already on GitHub main. Review local modifications before importing; retain sample limits, radii, random orders, seeds and denominators. |
| CASF crystal recovery and Best RMSD | Tables 2–3; Figures 1 and 3; SI gains/losses | `cli/analyze_conformer_sets.py`, `analysis/metrics.py`, `analysis/dataset.py`; `cli/build_master_csv.py`, `cli/build_dashboard_db.py` | `P/results-data/three-dataset-tables/`, `ref-panel/`, `core-ref-protocol/`; selected per-entry database rows | Keep both ChEMBL-count and 1,000-candidate analyses, saved PB membership and the stored ChEMBL baseline. Export stable per-entry tables in addition to SQLite. |
| PLINDER reference coverage/precision and matching distances | Tables 2 and 4; Figure 1; SI threshold curves, molecule tracking and validity | `analysis/druglike_covmat.py`, `analysis/plinder_panel.py`, `cli/analyze_plinder.py`; `scripts/eval_druglike_conformers.py`, `scripts/eval_druglike_covmat.py` | `P/plinder22-data/`, `P/results-data/build_druglike_table.py`, `P/appendix-data/build.py`, `P/results-data/diversity-combined/` | Publish full generated-to-reference distance matrices or a reproducible route from coordinates; saved minima alone cannot support every filtered/subsampled analysis. This is multi-reference recovery, not a drug-likeness score. |
| Common-geometry energy analysis | Figure 2; SI energy table | `analysis/common_protocol.py`, `docs/ref_protocol_analysis/calculate.py`, `analysis/plinder_panel.py`; `P/energy-data/rescore_fast.py`, `P/results-data/qwen-v2/calculate.py` | `P/energy-data/`, `P/results-data/core-ref-protocol/`, `plinder-energy/`, `qwen-v2/` | Keep the no-optimization, common-hydrogen MMFF94s protocol, per-conformer energies, failed measurements and matched geometric-diversity denominators. Do not substitute the older generic energy summaries. |
| Recovery and matching as a function of sampling budget | Figure 4 | `analysis/common_protocol.py`; `docs/ref_protocol_analysis/calculate.py`; `P/sampling-data/analyze.py`; `P/results-data/plinder-sampling/calculate.py` | Candidate counts and distance arrays; archived per-molecule curves and renderer in `P/results-data/plinder-sampling/` | Preserve exact uniform-subset probabilities and panel-specific budget definitions. Generic older valid-only random-K scripts are not interchangeable with this calculation. |
| Size/flexibility strata and comparison with ChEMBL | Figure 5; SI composition and recovered/lost ligands | `P/results-data/ref-panel/export.py`, `build_supporting.py`; `P/results-data/size-flexibility/build_figure.py`; `P/appendix-data/build.py` | Per-entry recovery, fixed reference descriptors and cohort membership | Keep as lightweight derived analyses. No separate generation run is needed. |
| Conformational landscape examples | Figure 6, staurosporine and actinonin | `V/apps/landscape/pipeline/real_diversity_full.py` and required pipeline helpers; `P/results-data/conformer-landscapes/build_figure.py` | `landscape-data.json`, `landmark-sources.json`, `reference_distances.npz`, reference order and all source identities determining the projection | Renderer and compact inputs are in paper Git. Reconstruct and verify the upstream projection/landmark workflow; it uses more sources than the three displayed methods. Preserve exact frame inputs rather than silently refitting. |
| Pharmacophore query construction and generator allocation | Figure 7, Table 5; SI four query families, full grid, validity and paired intervals | `analysis/plinder22_cdpkit.py`, `cli/cdpkit_plinder22_exploration.py`, `analysis/dataset_recipes.py`, `analysis/pharmacophore.py`; shared helpers in `analysis/plinder22_ligandscout.py`; `config/pharmacophore_exploration_plinder22.yaml`; relevant tests | `data/results/cdpkit_plinder22_exploration_v1/`; prepared reference catalog/native inputs; `P/results-data/cdpkit-pharmacophore-mixture/` | CDPKit driver/core/config/tests are untracked here. Its imports and prepared-input dependency mean copying two files is insufficient. Preserve query records, source sample indices, PB/identity masks, matching outputs and bootstrap settings. See the code-hash gap below. |
| Qwen pharmacophore cache completion | Methods for allocation experiment | `scripts/topup_pharmacophore_qwen.py` and exact inference dependencies/settings | Original cache, completed cache, top-up manifest, added candidate identities, attempts and seeds | Keep separate from the primary PLINDER benchmark cache. Main Qwen evaluation uses 21,947 supplied conformers; this experiment completed the cache to 22,000. |
| Adaptive conformer-budget policy | Table 6; SI source controls and population-target sensitivity | `scripts/analyze_casf_saturation_source_policies.py` at benchmark commit `900b5a9f5610ee4f0aef8c1a97428a870441fa76`, plus imports including geometric-saturation helpers | `P/results-data/casf-saturation-policy/metadata.json`, `per-ligand.csv` and summary tables | Exact driver is committed on another local history line and absent from this checkout/main. Recover that revision and dependencies. Do not substitute the similarly named preliminary or retention experiments. Preserve imputed rejected slots and stream ordering. |
| Acetazolamide torsion example and rotor-definition audit | Discussion figure; Methods and interpretation | `V/scripts/analyze_torsional_landscapes.py`, `build_torsional_diversity_discussion.py`, `audit_druglike_rotatable_bonds.py`; trace Qwen-specific source extraction too | `P/results-data/torsional-diversity/`, including arrays, atom quartets, source hashes and renderer | Three named scripts exist outside a recognized Git checkout and match paper-recorded hashes. Preserve them and resolve their dependencies/paths. README references `verify.py`, but that file was not found in the canonical archive. |
| Qwen model size/representation comparison | SI aggregate and molecule-level figures, validity matrix | Same PLINDER metric engine; `docs/qwen_four_model_options/analyze.py`; `P/results-data/qwen-size-representation/` figure scripts | Exact four current v2 checkpoint identities, per-molecule metrics, training audit and exclusion manifests | Keep four-model comparison; do not reintroduce the old step-64000 variant. Model exports and training provenance belong in the release manifest or linked model release. |
| Training exclusions and tokenizer/model provenance | Main Methods; training SI | Exact executed dedup/filter scripts and manifests in `P/method-data/training-audit/`, `selection-audit/plinder/`, plus Qwen/CoordToken project records | Tokenizer and model IDs/hashes, training configs and split/exclusion summaries | Separate identity exclusions from similarity neighborhoods; distinguish source code evidence from proof of the executed run. Outstanding lineage TODOs remain explicit. |
| Dashboard and final displays | Companion viewer; all paper outputs | `analysis/dataset.py`, dashboard DB builders and selected `apps/dashboard/`; active paper renderers | Frozen SQLite/CSV exports, palettes, figure/table inputs and verifier scripts | Retain the viewer if desired, but make offline analysis and paper reproduction work without Streamlit. Pin downloads instead of resolving a changing “latest” release. |
| Final large dataset | Planned resource accompanying paper | Current production/index/validation code in the production worktrees, selected after final protocol is frozen | Molecular index, generation and validation manifests, shards/checksums, per-molecule counts | A separate deliverable from the benchmark caches. Inventory its actual final recipe and exports before claiming it is released. Do not import every pilot launcher. |

## What is already safe in Git, and what is not?

The original matching, CASF analysis, PLINDER RMSD/coverage, clustering, common
energy/sampling helpers, database builders and dashboard are largely already on
GitHub main. Several versions in the research checkout have uncommitted changes.
Those changes need comparison, not blind copying over main.

The main additions to recover are:

- **Untracked in this checkout:** CDPKit experiment code/config/tests and its
  prepared-input helpers; independent PLINDER torsion generation code (also saved
  in the paper); several audit and plotting tools.
- **Committed elsewhere:** the exact adaptive-budget driver and supporting code.
- **In another source directory without recognized Git history:** landscape
  calculations and the three verified torsion/descriptor scripts.
- **Already tracked in the manuscript repository:** many final CSV/NPZ inputs,
  renderers and provenance records. Preserve this work instead of recreating it
  from old dashboard exporters.
- **External data:** evaluated conformers, references, full distance matrices,
  validity masks, native structures, queries and some intermediate results.
  Their absence from Git is normal; they need versioned downloadable archives.

`file-inventory.csv` distinguishes presence on the release base, tracking in the
research checkout, and current file hashes. It is a targeted inventory, not a
complete recursive dependency closure or a backup of all worktrees.

### Two provenance gaps found during this audit

1. The current `plinder22_cdpkit.py` and its CLI do not match the implementation
   hashes in `data/results/cdpkit_plinder22_exploration_v1/queries/manifest.json`.
   That manifest records query construction, not necessarily the last aggregation
   revision. Locate the executed source snapshot or explain subsequent changes,
   then verify query and summary parity. Do not infer an incorrect result from
   the mismatch alone, and do not label today's files the executed version.
2. The torsional-diversity paper README describes a `verify.py` that is absent
   from the canonical archive. Locate it or supply the stated checks during
   migration. The three external analysis scripts themselves match recorded hashes.

## Data to publish

The **benchmark archive** should contain:

- Exact molecular identities/SMILES, core94/ref1044 selections, PLINDER22 reference
  records and coordinate files, and the evaluated stored ChEMBL3D conformers.
- Exact generated coordinates for every paper method/panel/target. Keep original
  candidate IDs and order. Where a smaller pool is a subset, archive the indices
  rather than duplicating coordinates unnecessarily.
- PB results/masks and any separate identity/stereo gates, failure/attempt counts,
  and method/run metadata. Re-running stochastic validity checks must not silently
  redefine the ensemble underlying the published tables.
- PLINDER pairwise reference distances, CASF candidate-to-crystal distances,
  per-conformer energies and per-molecule summaries. These permit inexpensive
  reproduction of derived results without repeating costly geometry calculations.
- Pharmacophore reference catalog, native ligand/receptor inputs and mappings,
  construction/held-out identities, feature/query records, hit membership,
  sampling indices, and completed-Qwen cache provenance.
- Projection/landmark inputs, torsion arrays and descriptors, adaptive-budget
  ordering/slot definitions and per-ligand results.
- Checksums, format/schema notes, dependency versions and a small runnable example.

Keep the original pickle files as evidence if useful, but provide interoperable
SDF plus CSV/JSON metadata for consumers. Verify coordinate/identity/order parity
when exporting; do not regenerate or optimize structures during repackaging.
Use stable data-release URLs and a fixed version. Check applicable source-data
redistribution terms before choosing which reference files to redistribute;
otherwise provide accession manifests and acquisition instructions.

## Minimal migration sequence

1. **Inventory first (this commit).** Keep the current branch as an additive
   workspace. No old files or histories are removed; no new default branch is set.
2. **Preserve the missing source.** Import selected untracked/external files with
   their origin and hash; recover the adaptive driver at its recorded revision.
   Review local modifications individually. Preserve executed originals before
   making portability edits.
3. **Make one data layout.** Use `data/paper-release/<version>/` with `panels/`,
   `ensembles/`, `validity/`, `derived/`, and `pharmacophores/`. This is a proposed
   layout, not a claim those files already exist. One config points to this root;
   input paths are relative to it, and outputs go to a separate chosen directory.
4. **Port one calculation at a time.** Start with clustering, CASF recovery and
   PLINDER COV/MAT. Compare outputs against frozen paper values, then port energy,
   sampling, pharmacophores, adaptive budgets and illustrative analyses. Do not
   alter scientific filtering/threshold rules as part of moving paths.
5. **Connect displays.** Use the current paper renderers and compact data, with a
   documented export from the recalculated summaries. Keep canonical manuscript
   editing in its existing repository; link a fixed manuscript revision.
6. **Validate from a fresh checkout.** Run relevant tests, a small coordinate-to-
   metric example, and table/figure parity checks. Full recomputation can be a
   separate documented command; the default quick start should be inexpensive.
7. **Publish when ready.** Add a concise front-page README linking paper, benchmark
   data, final dataset and reproduction. Push/review the branch, then choose how
   to make it the public entry point. No orphan history or force push is needed.

## Decisions that must not be hidden by cleanup

- Current paper FlowR results include our adapter's cleanup and rejection/redraw
  behavior. The new unprocessed audit is not interchangeable data. Preserve both
  separately; decide and document the evaluated procedure before final release.
- Current CASF recovery uses saved PB-passing pools; main PLINDER coverage uses
  full supplied pools with PB reported separately; pharmacophore matching has
  its own PB/identity gates. Preserve these distinctions until the scientific
  protocol is explicitly revised.
- The new resource's final source mixture and per-molecule budgets need their own
  generation manifest. Benchmark caches do not by themselves constitute that release.

The older Pharmit/ATC48 experiment, abandoned figure alternatives and unrelated
training experiments are not current-paper reproduction requirements. Leave them
where they are; they do not need to be promoted into the release workflow.

## Completion status

The B200 optimization and production sources have now been consolidated on `main`
and merged into `paper-release`. Start with the [four-part generation guide](../B200_GENERATION.md).
It distinguishes Qwen optimization, Qwen production, compiled LoQI optimization,
and the exact archived custom LoQI production runtime. Imported source identities
are recorded in `docs/reproducibility/consolidated-source-manifest.json`.

Validation passed 723 tests, with 13 skipped; no GPU jobs or scientific analyses
were rerun. Existing dashboard assets were linked for local test coverage, not
bundled as new release data. The broader paper-analysis inventory above remains
a snapshot against the original release base. Current pharmacophore, budget and
torsion consolidation status is recorded in the experiment guide; unrelated
landscape and other analysis migrations remain separate work. No manuscript or generated ensembles
were changed, and no full workspace backup was made.

The final-dataset structural-validation code, six CPU launchers, two frozen
configs, five test files, protocol and dated results report are now committed
on both branches. See [structural validation](../B200_GENERATION.md#structural-validation-after-generation).
The source snapshot is preserved with per-file hashes; its profile hashes match
the report. The full test suite passed 737 tests with 13 skipped. No production
validation jobs were rerun. The recorded results cover full Qwen validation and
the LoQI >=128-total-atom subset, not the complete LoQI population. Large
validation outputs remain external at the documented locations.
