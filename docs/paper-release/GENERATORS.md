# Benchmark generation records

The [paper map](../../paper/README.md) identifies the evaluated ensembles.
[Provenance](../../paper/reproduction/provenance/) contains the recovered code,
weight hashes, and audit results. Source copies retain the cluster paths and
imports used in the research projects. They document how the ensembles were
created. To reproduce the measurements, start from the saved conformers in
the [reproduction guide](../../paper/reproduction/README.md).

## Qwen

[All four exports](../../paper/reproduction/provenance/qwen.json) matched the
SHA-256 digests in their export manifests, including each consolidated weight
file and its eight shards. Both 1.7B runs also have matching preflight export
digests. The [source snapshots](../../paper/reproduction/provenance/sources/qwen/)
include the original and derived configs, sampling settings and inference code.

| Representation | Size | Step | Core and PLINDER batch | Ref batch | Benchmark launcher source |
| --- | --- | ---: | ---: | ---: | --- |
| Binned ±12 | 0.6B | 66057 | Unrecorded | 256 | Original launcher not located |
| Binned ±12 | 1.7B | 66057 | 128 | 128 | 78452d760 |
| FSQ | 0.6B | 41054 | 256 | 256 | 0cb55b191 |
| FSQ | 1.7B | 41054 | 128 | 128 | 15d57d207 |

Job records give 1,000 requests per molecule, temperature and top-p of 1,
seed 42 on core and PLINDER, and seeds 42–45 on the four ref shards. The
ref generation shards each contain 261 SMILES. Some downstream jobs
expanded those samples to more crystal entries before the final selection.
All four sets of logs identify bfloat16 and EOS token 151672. Matching log
headers include retries. The 3DMolGen inference and sampling files match
commit 8c5bb57063c607354648ecc3b2565bab1b7fcbbe in YerevaNN/3DMolGen.
The implementation selects top_p_sampling1 and allows 1,000 new tokens.
The export records name Transformers 5.14.1 where provided. The jobs did
not log the complete resolved generation configuration, including inherited
top-k. Do not infer it from top-p.

Both FSQ models used the decoder identified by SHA-256
`37e5aa88c6e3de1dc04e87797b24ee1289eabc05b629719e3963301711390b32`.
The derived configuration and training manifest establish the binding.
See the [training audit](../../paper/current/method-data/training-audit/).
The main PLINDER pool has 21,947 records. Only the pharmacophore experiment
uses the [53 additional conformers from 59 attempts](../../paper/current/results-data/pharmacophore-query/pilot-qwen-topup-manifest.json).

## External methods

[External records](../../paper/reproduction/provenance/external.json) list
full Git revisions, local changes, checkpoint hashes and observed environments.
Each available checkout has a single clone entry in its HEAD reflog.
These revisions identify the recovered sources. The original jobs did not
hash every imported file or save all environment overrides. The table gives
the recovered adapter settings unless explicitly confirmed by run metadata.

| Method | Checkout | Sampling and processing |
| --- | --- | --- |
| LoQI | 3f1c3fe | 25 diffusion steps, stereochemical bonds, explicit hydrogens and atom-aware batches. No additional minimization. The local diffusion checkpoint matches the [released checkpoint](https://doi.org/10.1184/R1/31441570.v1) by MD5. |
| Torsional Diffusion | 5f713b4 | drugs_default, RDKit starting geometries, randomized torsions and 20 denoising steps. Pre- and post-MMFF are off in the PLINDER launcher and off by default for core/ref. |
| MCF drugs-L | 5dc9434 | Standard sampler with 32 eigenfunctions. Coordinates are rescaled per axis. The local patch changes the visualization directory. |
| NExT-Mol DMT-L | 1de5b1f | drugs_dmt_l_e2999, 100 steps, MoLlama disabled. The patch covers optional imports and a function signature. |

The [PLINDER script and logs](../../paper/reproduction/provenance/sources/plinder/)
cover 92 jobs across the four methods and 23 shortlisted ligands. Only the
22 selected ligands were evaluated. Batch defaults in table order are 512,
128, 250 and 250. The script at 7e82c057b passes seed 42 to the last three
samplers by default. It does not explicitly seed LoQI's diffusion draws.
The later sharded launcher has different seeding logic. The
[core/ref manifests](../../paper/current/method-data/generation-records/)
agree with all 9,104 retained counts for these methods and both budgets.
Some pools were regenerated using the [single-ligand adapter](../../paper/reproduction/provenance/sources/casf/).
The individual run overrides cannot all be recovered from present defaults.

### FlowR

The [launcher and adapter](../../paper/reproduction/provenance/sources/flowr/)
describe the processed ligand-only comparison used by the manuscript.
All ten saved logs name flowr_root_v2.2_mol.ckpt. The current local file
matches the [authors' file](https://drive.google.com/file/d/1eaazPXBL3Kpk5unXmQWFWtOfJKP1N9uj/view)
by SHA-256. Historical jobs did not record a weight digest or the training
switch for fixed-graph inpainting.

The adapter uses a harmonic graph prior, 100 integration steps, hydrogen
addition and up to 200 force-field iterations with MMFF and UFF fallback.
It accepts reflection when it restores the requested stereochemistry.
Strict mode discards unresolved stereochemical mismatches and draws again,
up to 20 rounds on core/ref or 40 on the PLINDER shortlist. The resulting
candidates are the starting budget for benchmark scoring. PoseBusters
failures are not replaced. The separate unprocessed experiment is excluded.

## Classical methods and stored comparison

- [Core/ref implementation](../../src/casf_benchmark/generation/conformer_sets.py)
  uses ETKDGv3 and independent raw and minimized pools. The CLI defaults
  to seed 42 with deterministic per-ligand and batch offsets. Exact build
  and overrides are unavailable for some jobs.
- [PLINDER RDKit](../../paper/reproduction/provenance/plinder/rdkit-raw.json)
  records seed 42. MMFF94s used the raw coordinates in order for up to 500
  iterations. [Independent torsion records](../experiments/independent-torsion/evidence/)
  give the actual PLINDER starts, seeds and rejection counts. Only the RDKit
  part of the earlier minimized-run notes applies to the current comparison.
- [ChEMBL3D v1](../../paper/reproduction/provenance/chembl3d/) supplies the stored
  stereoisomer comparison and core/ref torsion starts. ChEMBL34 production
  has its own [source, sampling and validation records](../../paper/production/README.md).
