# ChEMBL34 production and release records

The full library contains **1,245,841,135 passing conformers for 1,740,174 structures**.
The smaller download contains **124,669,425 conformers for the same structures**.
This directory preserves the manifests, checksums, sampling plan and targeted stereo
review. These records refer to external data. No public download has been published here.

## From ChEMBL34 to the two downloads

1. Build the [parent index](../../docs/CHEMBL34_GENERATION_INDEX.md) and apply the
   [strict stereochemistry procedure](../../docs/CHEMBL34_EXPLICIT_STEREO_INDEX.md)
   with RDKit 2026.09.2. The [index audit](../current/results-data/generation-production/chembl34-index/)
   gives the exclusion counts, vocabulary, policy and identifier checks for the
   1,763,929 generator inputs. The two index modules match the recorded stereo
   hashes at `e312f9424`. The [parent builder patch](parent-index-builder.patch)
   records the one SQLite connection change needed to recover the earlier parent
   builder at `17bd3ff42` from that version.
2. Run the [Qwen and LoQI campaigns](../../docs/B200_GENERATION.md). The
   [actual budgets](../current/tables/production-accounting.tex) differ from the
   9:1 benchmark schedule. Apply the [16 structural checks](../../docs/generated_dataset_validation_protocol_v1.md)
   to Qwen and both disjoint LoQI populations. The [completed report](../../docs/generated_dataset_validation_results_2026-12-09.md)
   and [receipts](../current/results-data/production-validation/) cover all three.
3. [Combine the releases](../../src/casf_benchmark/validation/combine_generations.py)
   by structure identifier. The [combined index](chembl34-qwen-loqi-v1/dataset.json)
   points to the three original stores. Use [the reader](../../src/casf_benchmark/validation/combined_dataset.py)
   and [shard mapping](chembl34-qwen-loqi-v1/shards.parquet) with their external
   attempt tables, Zarr coordinates and SDF templates. The full release selects
   rows with `structural_valid`. The combined index also records failed attempts.
4. [Draw 10%](../../src/casf_benchmark/validation/sample_generations.py) uniformly
   without replacement within each generator using seed 20261215 and 128 parts.
   The [plan](chembl34-qwen-loqi-valid-10pct-plus-v3/plan.json) records the draw
   for each contributing shard. [Supplement](../../src/casf_benchmark/validation/complete_sample_coverage.py)
   the 124,584,114 selected conformers with one passing draw per missing eligible
   structure, using seed 20261216. This adds 85,311 conformers. The 23,755
   structures without passing output stay outside both downloads.
5. [Compute properties](../../src/casf_benchmark/validation/release_properties.py)
   with the [recorded environment and protocol](chembl34-qwen-loqi-properties-v1/dataset.json).
   [Finalize and project](../../src/casf_benchmark/validation/finalize_release_properties.py)
   by ligand, generator and attempt. [Package the sample](../../src/casf_benchmark/validation/package_sample.py)
   with corrected templates and unchanged XYZ values. The [v3 data dictionary](chembl34-qwen-loqi-valid-10pct-plus-v3/README.md)
   describes joins, energy availability and the targeted review of 5,247 conformers.
   The [archive checksum](chembl34-qwen-loqi-valid-10pct-plus-v3.zip.sha256) identifies
   the 46,147,617,067-byte ZIP.

## Reproduce the production results

Run from the repository root in the [test environment](../reproduction/README.md#run).
The ordinary release check uses only Git files. It reconstructs sampling allocations
and seeds, checks table identities and compares the two release manifests.
With the final SQLite index and the extracted v3 sample, the following commands
also check the ordered generator inputs and recompute Table S17.

```bash
python scripts/verify_paper_release.py
python paper/current/results-data/generation-production/chembl34-index/verify.py "$INDEX_DB"
python paper/current/results-data/production-validation/summarize_release.py "$V3_DIR" > reproduced.json
diff -u paper/current/results-data/production-validation/release-summary.json reproduced.json
```

Keep the original directory name `chembl34-qwen-loqi-valid-10pct-plus-v3` for
the exact JSON comparison. The production root used locally is
`/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final/`.
See the [recorded source paths](../current/results-data/production-validation/sources.json)
for the three original validation stores. Their large coordinate data are needed
for the [600-structure clustering analysis](../current/results-data/library-design/README.md).
The filenames beginning with `figure-7` there supply Figure 8C, Figure S7 and
Table S16. The separate 10,000-structure analysis in the [CPU job notes](../../docs/chembl34_sample_release_ysu_plan.md)
does not supply these results.

## Rebuild combined data from the three validated stores

Use a new working directory and the production environment recorded above
(RDKit 2026.03.5, NumPy 2.2.6, PyArrow 25.0.1). Set `QWEN`, `LOQI_SMALL`
and `LOQI_LARGE` to the three source releases in their listed order.
The following commands describe the stages. They require production storage
and CPU capacity. Each worker takes its task number from the Slurm array.

```bash
python -m casf_benchmark.validation.combine_generations --qwen "$QWEN" --loqi-lt128 "$LOQI_SMALL" --loqi-ge128 "$LOQI_LARGE" --output "$WORK/combined"
python -m casf_benchmark.validation.sample_generations --root "$WORK/combined" --output "$WORK/draw" --seed 20261215 --parts 128
python -m casf_benchmark.validation.complete_sample_coverage --root "$WORK/combined" --base "$WORK/draw" --output "$WORK/supplemented" --seed 20261216
python -m casf_benchmark.validation.release_properties prepare --root "$WORK/combined" --output "$WORK/properties" --tasks 48 --workers 4
# Run once for every task 0 through 47, then wait for all workers.
python -m casf_benchmark.validation.release_properties worker --output "$WORK/properties"
python -m casf_benchmark.validation.finalize_release_properties --output "$WORK/properties"
python -m casf_benchmark.validation.finalize_release_properties --output "$WORK/properties" --sample "$WORK/supplemented"
python -m casf_benchmark.validation.package_sample --source "$WORK/supplemented" --properties "$WORK/properties" --output "$WORK/chembl34-qwen-loqi-valid-10pct-plus-v3"
```

The raw campaign and all production checks were not rerun during consolidation.
The recorded checksums apply to the original files. A new build can differ in
timestamps, paths and serialization.
