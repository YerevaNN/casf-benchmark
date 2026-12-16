# Reproducing the current paper

The [experiment map](../README.md) follows the main text and Supporting Information.
The checks below use the paper's archived measurements and, where specified,
external coordinates. See the [production guide](../production/README.md) for
the full ChEMBL34 library, 10% sample and data requirements.

The [generator inventory](../../docs/paper-release/GENERATORS.md) and
[additional checks](provenance/README.md) cover the available pre-filter pools,
atom-order correction, archived masks and CDPKit replay. The saved figures and
tables reproduce the manuscript before the atom-order correction.

## Current release checks

- 862 repository tests passed and 13 skipped with the external dashboard assets.
- All 16 active PDFs rebuilt and matched the archived pages rendered at 144 dpi.
  Nine generated TeX table files matched byte for byte. The remaining tables
  are preserved in the manuscript, including tables written directly in the text.
- All 13 [original PLINDER distance matrices](plinder-matrices/) match the
  recorded hashes and reproduce the paper's MAT and coverage in both directions
  for 286 method–ligand pairs. The release verifier runs this check offline.
- The ChEMBL34 input digest, all 1,763,929 ordered identifiers and SMILES,
  production overlap, 600 selected IDs and size strata matched the original files.
  Independent coordinate checks matched one structure in each of the six groups.
- The recorded shard draws and seeds reproduce the original sampling plan.
  The 46.15 GB v3 ZIP passed SHA-256 and the full extracted sample reproduced
  the archived release summary byte for byte.

## Coordinate checks from the benchmark audit

These checks used the December 14 bundle and the same benchmark data as the
current paper. They were performed with RDKit 2025.09.6. The original
[alignment audit](../current/method-data/evaluation-settings/) also covers all
27,030 core/ref pools and reports no hit classification changes.

| Check | Result |
| --- | --- |
| Complete CASF pool inventory | All 22,760 selected SDF pools match the paper's counts: 11,435,387 evaluated conformers. |
| CASF coordinates | 80 complete pools: ten methods, two budgets, two molecules from each panel. All 520 recovery, count and clustering checks agree. |
| CASF energy | 40 ChEMBL-count pools; all 240 common-hydrogen MMFF94s summary values agree. No coordinate optimization. |
| PLINDER validity and energy | All 20 smoke-test pools reproduce the saved PB pass counts and energy statistics. |
| Full PLINDER coordinate rerun | All 22 molecules × ten generators, 5,720 comparisons. All cluster and recall values agree; 81 strict matching/precision comparisons differ. MAT rankings are unchanged; primary Qwen has no strict mismatches. See the aggregate comparison below. |
| PLINDER coordinate smoke test | All ten methods, two molecules, complete supplied pools. Counts, clustering and coverage agree; five MAT values differ at the strict 0.000001 Å tolerance. Largest difference: 0.000184 Å. These differences also occur with the recorded RDKit version. |
| Pharmacophore native screen | Fresh candidate feature extraction and screening for Acetazolamide: 20 queries × 4,000 conformers, all 80,000 Boolean decisions agree. |
| Pharmacophore primary comparison | Reaggregation from archived screening matrices: all 601 queries and eight generator/mixture arms agree to 1e-12. |
| Adaptive budget code | Two ligands, all three source policies: all 146 per-ligand rows agree. This does not re-estimate the full-panel recommendation. |
| Qwen appendix comparison | All additional generation pools found. Eight CASF pools and six additional PLINDER pools reproduce their matching values and counts; PLINDER clustering also agrees. |
| ChEMBL3D export | All 1,138 baseline pools (79,362 conformers) exported with count/energy validation. Four baseline pools also reproduce recovery and clustering. |

Detailed comparisons are in [reports](reports). Display reproduction uses saved
numbers; it is not evidence that every upstream calculation has been rerun.
CASF smoke checks use the new data bundle, not the original generation folders.
The full PLINDER rerun changes method-mean MAT-R by at most 0.000131 Å and
precision at 0.75 Å by at most 0.00455 percentage points. The MAT-R and MAT-P
rankings are unchanged. [Per-method differences](reports/plinder-aggregate-comparison.csv)
and [the interpretation](reports/plinder-interpretation.json) preserve the
exceptions instead of weakening tolerances to make the checks pass.

## Data

The local benchmark bundle is:

```
/mnt/weka/mbedrosian/release-artifacts/casf-benchmark/paper-reproduction-2026-12-14/
```

The [bundle record](data-bundle.json) identifies 54,102 checksum-verified files
(49.27 GB). The complete [input manifest](coordinate-inputs.json.gz) is tracked
in Git, including original paths and bundle-relative paths.

It contains the selected CASF **post-PoseBusters** coordinate pools and attempt
indices, experimental CASF references, the ten main PLINDER generation pools,
the three additional v2 Qwen PLINDER pools and their CASF ref pools, cleaned
PLINDER references, the exported ChEMBL3D baseline, pharmacophore
source pools (including topped-up Qwen), and dashboard test assets. Git holds
manifests and checksums; it does not hold these large coordinate files.

The separately preserved experiment archive supplies the full pharmacophore
inputs and screening matrices:

```
/mnt/weka/mbedrosian/release-artifacts/casf-benchmark/experiments-2026-12-11/
```

Its tracked inventory is [artifact-files.csv](../../docs/experiments/artifact-files.csv).
Neither archive currently has a public download URL. Neither is the final
billion-conformer production dataset. The [production manifests](../production/) describe the full and smaller downloads.

## Run

Use Python 3.13 and a new environment. The tested versions are frozen here:

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r paper/reproduction/environment-freeze.txt
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate
```

RDKit drawing may need the Linux `libXrender` library. On this server
it is supplied by `/opt/conda/lib`; use
`export LD_LIBRARY_PATH=/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`.
On another machine, install the equivalent system library. `plotly` is required
by the molecule-tracking renderer. The old Python 3.10 setup cannot install the
current production extra because its PyArrow requirement needs Python >=3.11.

The index workflow requires RDKit 2026.09.2. The archived raw benchmark
reruns used 2025.09.6, and production used 2026.03.5. Use a separate environment
when repeating those runs. The frozen environment here covers the release checks
and figure rendering.

Verify the Git files, then rebuild displays in a new directory.

```bash
python scripts/verify_paper_release.py
python scripts/paper_reproduction/render.py --output /tmp/paper-displays-new
```

The renderer returns a nonzero exit code if a script fails, an active PDF differs at 144 dpi, or a table file changes. Font and plotting library versions can affect rendering.

All output paths below must be new directories. Set `PAPER_DATA` to the data
bundle and `EXPERIMENT_DATA` to the experiment archive above:

```bash
python scripts/paper_reproduction/coordinates.py \
  --manifest "$PAPER_DATA/manifest.json" --data-root "$PAPER_DATA" \
  --output /tmp/plinder-smoke-new --workers 8

python scripts/paper_reproduction/casf_coordinates.py \
  --manifest "$PAPER_DATA/manifest.json" --data-root "$PAPER_DATA" \
  --output /tmp/casf-smoke-new --workers 8

python scripts/paper_reproduction/pharmacophore.py \
  --archive "$EXPERIMENT_DATA" --output /tmp/pharmacophore-check-new
```

For every PLINDER molecule, add `--all-molecules`. Add `--posebusters` to replay
validity and energy as well. The default smoke test uses Acetazolamide and
Fosmidomycin, with the full supplied ensembles, not a truncated conformer sample.
It returns a nonzero status when any strict numerical comparison fails and
writes the differences; it does not replace the paper values.

Replay the two-ligand adaptive-budget smoke test with the existing analysis:

```bash
python scripts/analyze_casf_saturation_source_policies.py \
  --manifest data/mapping/casf16_ref_dedup_selection_v1.csv \
  --qwen-root "$PAPER_DATA/casf/ref/qwen_1p7b_v2_coordtoken_step41054_fixed" \
  --loqi-root "$PAPER_DATA/casf/ref/loqi_raw_fixed" \
  --output-dir /tmp/saturation-check-new --limit 2 --workers 4
```

Remove `--limit 2` to run the complete selected panel. Add `--energy-only` to the
CASF coordinate-check command to check the common-hydrogen energy summaries.
Use `--baseline-only` for the exported ChEMBL3D pools, or
`--qwen-comparison-only` for the appendix comparison. PLINDER `--labels` accepts
the four current v2 labels as well as the main methods.

To run the existing test suite, copy `dashboard/` files from the bundle into
`data/results/`, preserving any existing files, activate the environment and run
`pytest`. Those data files are intentionally external to Git.

## Limits still relevant for release

- The original December 14 CASF bundle holds PB-filtered pools. They reproduce downstream
  measurements, but replaying the original rejection decisions also requires
  pre-filter conformers and the executed validity settings. The separate
  [raw inventory](provenance/README.md) covers the recovered subset.
- PLINDER MAT smoke differences are small but real at strict precision. Do not
  silently round them away or claim bitwise reproduction. The original caches
  and regenerated metrics are kept separately for investigation. The archived
  evaluator (SHA-256 `6e4462c…`) used in-place alignment of shared probes across
  reference-row threads. Commit `0cb55b191` changed this to copy each probe;
  this branch uses the corrected code. This is a concrete potential source of
  order-dependent cache values, not proof of the cause of every difference.
  See [RMSD code provenance](reports/rmsd-code-provenance.json).
- The PLINDER sensitivity masks differ from the frozen counts in four pools.
  The [comparison](provenance/plinder/mask_inventory.csv) preserves both versions.
- All queries were rebuilt from verified features in their original order. We
  reran all 601 primary shared-ligand queries against the four source libraries.
  The rest of the grid uses saved candidate matches.
- Timing/GPU production experiments were not rerun. Their saved measurements
  and logs remain the evidence for the runtime and production displays.
- These checks do not change the unresolved scientific treatment of FlowR.
  The bundle preserves the processed FlowR pools actually used in the paper.
