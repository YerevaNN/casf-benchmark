# Generator provenance for the paper release

The supported release workflow is evaluation of the exact supplied ensembles.
Maintaining upstream inference software is outside that scope. We still preserve
what produced those ensembles: upstream identity, weights, settings, local code
changes and all postprocessing. An adapter that changes coordinates or redraws
failures is part of the evaluated method, not merely installation glue.

See the [current run records](../../paper/current/method-data/generation-records/)
and [execution settings](../../paper/current/method-data/evaluation-settings/) first.
The following inventory describes the initial source search. The canonical
manuscript source is `casf-benchmark-paper/jcim-overleaf/` (abbreviated `P/`).
Current checkout revisions and current defaults are not proof of executed versions.

| Pipeline | Evidence available | Details still required for a release record |
| --- | --- | --- |
| Qwen 1.7B FSQ | Primary ID `qwen_1p7b_v2_coordtoken_step41054`; `P/results-data/qwen-v2/plinder-generation-metadata.json` records seed 42, temperature 1.0, top-p 1.0, batch size 128, target 1,000, decoder/tokenizer hashes and parse/identity failures. CoordToken checkpoint SHA-256 `37e5aa88c6e3de1dc04e87797b24ee1289eabc05b629719e3963301711390b32`. Training records in `P/method-data/training-audit/`. | Archive exact inference source/dependencies and model weight checksums or fixed model-release manifest. Check CASF run settings separately rather than extrapolating PLINDER settings. Keep original and pharmacophore-completed caches distinct. |
| Four Qwen v2 configurations | `P/results-data/qwen-size-representation/`, current training appendix and v2 generation records identify the two sizes and representations. | Pin all four exports and evaluated caches individually; only current v2 models belong in this comparison. Do not use a model name alone as weight identity. |
| LoQI | Local sources under `/mnt/weka/mbedrosian/codex_dir/loqi`; existing CASF adapter and druglike launcher; LoQI audit records under `docs/loqi_plinder22_training_audit/`. Current checkout HEAD observed on 2026-12-11: `3f1c3fe015ca07b0d7f907d8f6ebc4b5dea7ba83`. | **Executed commit not established by this HEAD observation.** Recover generation-time revision/local diff, checkpoint checksum, command, seed, diffusion settings, retries, coordinate processing and environment for each panel. |
| Torsional Diffusion | Sources under `/mnt/weka/mbedrosian/codex_dir/torsional_diffusion`; paper identifies `drugs_default`; inspected adapter has optional MMFF off by default. | This root is not recognized as a Git checkout. Locate nested upstream checkout or archive source and checksums. Verify actual seed initialization, denoising steps, optional relaxation, checkpoint and command from run records. Defaults are not executed settings. |
| MCF drugs-L | Sources under `/mnt/weka/mbedrosian/codex_dir/mcf_drugs_l`; paper identifies large GEOM-DRUGS model and coordinate rescaling. | Locate upstream revision or source snapshot, weight checksum, sampling/rescaling parameters, seeds and adapter. The inspected root is not a Git checkout. |
| NExT-Mol DMT-L | Sources under `/mnt/weka/mbedrosian/codex_dir/nextmol_dmt_l`; paper uses DMT-L without MoLlama conditioning. | Locate upstream revision or source snapshot, weight checksum, command/config, seeds and local graph/coordinate handling. The inspected root is not a Git checkout. |
| FlowR / flowr_root | Local adapter `/mnt/weka/vtarasov/code/flowr_root/flowr/gen/generate_conformers_from_smiles.py`; paper identifies local v2.2_mol weights and force-field cleanup. Author's audit records harmonic graph inpainting, 100 integration steps, MMFF/UFF cleanup, stereo checking, reflection and refill. | Archive actual executed adapter and weights; confirm upstream/checkpoint lineage. This source root is not a Git checkout. Record hydrogen addition, minimization settings, reflection policy, all rejection/redraw limits and per-ligand attempts. Processed paper pools and unprocessed audit pools must have different IDs. Do not substitute upstream defaults. |
| RDKit raw/minimized | `generation/conformer_sets.py`, baseline launcher and paper's saved baseline source snapshots; ETKDGv3/MMFF94s procedures described in Methods. | Pin RDKit build and executed parameters/seeds for every panel. PLINDER minimized RDKit uses the saved raw pool; verify paired candidate order. Export failure/iteration-limit status as well as retained conformers. |
| Torsion raw/minimized | CASF seed manifest and `P/plinder22-data/independent-torsion/` code/provenance; PLINDER uses an ETKDG start with independently sampled raw/minimized pools. | Preserve exact seed coordinates, perturbation and clash rules, seeds, retry accounting, optimizer settings and masks. Avoid collapsing different panel initialization procedures into one undocumented default. |
| ChEMBL3D comparison | Stereochemical matching/loader code and selection records; stored conformer ensemble, not a new generator run. | Pin actual archive/version, coordinate indices and PB masks. Document the extraction so that the same stored ensemble is recovered. |

## One record per actual run

For each panel/method/target record:

- Stable run ID and displayed method name.
- Upstream URL and executed commit/tag; if unavailable, explicit TODO plus source
  snapshot checksum. Never invent an upstream commit from a current folder.
- Weight filename, SHA-256, download location and model/config identity.
- Environment versions and command/config, random seeds and sampler settings.
- Input molecule manifest checksum and requested budget definition.
- All local edits, coordinate transformations, stereochemistry corrections,
  minimization, filtering and retries; the adapter source or patch with attribution.
- Counts of requested/drawn/parsed/retained/PB-passing candidates and exhausted
  molecules, with denominators defined.
- Output checksum, candidate IDs/order and location in the benchmark data archive.

Original large generation outputs can live in a data archive rather than Git.
Small adapters and patches should remain available with the provenance documents.
Upstream source need not be vendored wholesale. Check licenses before redistributing
upstream code/weights and retain attribution. Future inference support is not
implied by providing the executed recipe and exact benchmark data.

## Immediate collection order

1. Start from the ensemble paths and checksums in the current manuscript evidence,
   not every directory named after a generator.
2. Collect adjacent generation metadata, configs and logs; associate them with
   those exact outputs.
3. Recover source/weight identities and local adapters; leave unresolved fields
   as TODOs with the evidence needed to resolve them.
4. Export coordinates with stable IDs and verify parity with original caches.
5. Publish those records alongside the fixed benchmark release.

No external inference environment was installed or generator rerun for this inventory.
