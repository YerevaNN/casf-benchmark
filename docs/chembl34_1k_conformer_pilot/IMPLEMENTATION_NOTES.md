# ChEMBL v34 1,000-target conformer pilot — implementation notes

Deployment baseline: `8360655a9a76bdfb758d7956bb7bb6f758f2604f`.
Branch: `codex/tiered-inference-deployment`.
Worktree:
`/home/mbedrosian/.codex/worktrees/79d1/casf-benchmark-chembl34-pilot`.
The previous pilot branch remains recoverable.

These notes record the assumptions used before the pilot pipeline was added.
Measured run outputs, when they exist, supersede the historical comparison
baselines below. Those baselines are not encoded as throughput constants.

## Population

The sampling unit is one row of

`/mnt/weka/mbedrosian/data/chembl3d_index/chembl3d_topology_smiles_index.csv`

The file has 5,434,128 CSV records and two layouts. The header is the
7-column enumerated-state table: `group`, `mol_id`,
`original_topology_smiles`, `isomeric_canonical_smiles`, `heavy_atom_count`,
`rotatable_bond_count`, `conformer_count`. That table is 3,565,748 records
and covers groups 007–157. ChEMBL3D was built from ChEMBL v34 with FixpKa,
Omega Classic, Flipper, and AIMNet2. Parent `mol_id` values are shared by
Flipper siblings, so `(group, mol_id)` is not a stereoisomer key. The
isomeric canonical SMILES is not a stereoisomer key either: 129,966 pairs
share `group|mol_id|isomeric_canonical_smiles` because RDKit canonicalization
drops invertible nitrogen stereo, while `original_topology_smiles` still
differs. `group|mol_id|original_topology_smiles` is unique in the 7-column
table, and no original SMILES is blank or contains `|`.

The same file then contains one malformed record (a SMILES split by a raw
newline; the intact row follows) and 1,868,379 rows of an 18-column export
for groups 050–157. Every 18-column `group|mol_id|original_topology_smiles`
already occurs in the 7-column table. Those rows are
`alternate_schema_duplicate` exclusions. They are not additional targets.
The malformed record is `malformed_index_row`. A 7-column row with a blank
or delimiter-bearing id still fails the build, as does a duplicate
original-SMILES id.

Stable topology id, UTF-8, separator `|`:

```text
{group}|{mol_id}|{original_topology_smiles}
```

The generator prompt is that original topology SMILES. Qwen and LoQI atom
order follow `MolFromSmiles` of the prompt, not the collapsed canonical
SMILES. Chemical problems are counted exclusions and are not dropped
silently. A later generation failure does not replace a selected target.
That requires a new selection version.

Score, UTF-8, lowercase hex SHA-256:

```text
SHA256("chembl34-pilot-v1|" + topology_id)
```

The 1,000 eligible rows with the smallest scores form the primary set, sorted
by `(score, topology_id)`. Python's built-in `hash()` is not used.

Eligibility, applied to the original topology SMILES with RDKit:

- SMILES parses and sanitizes.
- One connected fragment. LoQI's validator rejects disconnected structures.
- No radical electrons.
- Every element is in the LoQI supported set
  `{H, B, C, N, O, F, Si, P, S, Cl, As, Br, I, Se}`.
  The index SMILES are heavy-atom SMILES, so `H` appears only if explicit.
- Index `heavy_atom_count`, when present, matches the count of atoms with
  atomic number greater than 1. Explicit hydrogen and deuterium are not
  heavy atoms. Rows whose only extra atoms are explicit H or D stay eligible.
  Qwen's coordinate length is `MolFromSmiles(prompt).GetNumAtoms()`, including
  those explicit atoms (`prompt_atom_count`). LoQI's length is the `AddHs`
  count (`total_atom_count`); implicit hydrogens are not added twice.

No hard atom cap is declared by the Qwen 1.7B FSQ config
(`max_position_embeddings` 4096) or by the LoQI sampling config. Molecules that
exceed the historical Qwen `max_new_tokens=1000` budget stay eligible.
Generation records the failure and does not refill.

Rotatable bonds are the unique matches of

```text
[!$(*#*)&!D1]-!@[!$(*#*)&!D1]
```

returned by `get_rotatable_torsions` on the heavy-atom molecule. The index
rotatable-bond count is stored beside that count and is not the selection
definition. A macrocycle is an SSSR ring of size 12 or larger. Stereocenters
are `rdMolDescriptors.CalcNumAtomStereoCenters`. Formal charge is the RDKit
molecular formal charge. Total atom count is exactly
`Chem.AddHs(Chem.MolFromSmiles(prompt)).GetNumAtoms()`. This includes implicit,
bracket-declared, isotopic, and already explicit hydrogens exactly as LoQI builds
them; estimating the value as heavy atoms plus implicit hydrogens is incorrect for
bracket-declared H.

The release label is ChEMBL v34 because that is the ChEMBL3D source release.
The index has no release column. About 2.409 million structured ChEMBL v34
compounds is a labeled compound-count comparison, not the sampling population.
The frozen scan found 3,565,748 eligible enumerated states, so that compound
count is not an upper bound on the topology-level job.

## Frozen selection

Built from index SHA-256
`f0d5b8dadeb53c220ed95e6d8b1bc41aa85dd54286db37b78a67334af0109a06`
with RDKit 2026.09.2. Every 7-column row is eligible (3,565,748). Exclusions
are the 1,868,379 repeated 18-column rows and the one malformed line
(file data row 3,565,750). Corrected primary manifest SHA-256
`beb14a4b1905a1c6642b38fab2afb7be1dba2304d74834371ec19d34d10bad6e`.
The explicit-H correction changed descriptor rows but not target identity or order.
Sixteen of the 1,000 primary targets contain an explicit hydrogen. The smoke
file is a labeled 10-row subset of that primary manifest. The stress file is
separate and is not part of the primary metrics.

A stress cohort is selected from eligible rows outside the primary 1,000.
It is stored in a separate file and is not mixed into primary metrics.

## Generators

Qwen 1.7B FSQ is the checkpoint already used for the large CASF run labeled
`qwen_1p7b_fsq` / `qw1700_fsq_bigdata_sft`:

- Model: `/mnt/weka/fgeikyan/checkpoints/qwen3_06b/260620-0722-1ddf-qwen3_17b_fsq_bigdata_sft_6e/step-28320-hf`
- Tokenizer: `/mnt/weka/vtarasov/code/3DMolGen/src/molgen3D/training/tokenizers/Qwen3_tokenizer_fsq_4096`
- FSQ codec: `/mnt/weka/fgeikyan/fsq/new_checkpoints/full_d1024_v4096_b128_lr0_0001_20260327_131937/last-v2.ckpt`
- Historical call: temperature 1.0, top-p 1.0, batch 256, `max_new_tokens` 1000,
  serialization `fsq`, no binned decoder.
- Decoder path: `MolFSQModel.decode_text` then the cartesian SMILES decoder.
  That path is copied from
  `/mnt/weka/vtarasov/code/3DMolGen/src/molgen3D/evaluation/inference.py`.
  The in-repo `3DMolGen` tree does not contain this FSQ decoder.

The historical CASF log
`20260713_120546_qw1700_fsq_bigdata_sft_step-28320-hf_casf16` spans
2026-07-13 12:05:46 to 13:33:09 (5,243 s) for 285 × 1,000 scheduled prompts,
about 54 attempts per wall-clock second including mismatch logging. The
64.5 conformers/H100-second figure is a comparison baseline, not a constant
used by the projector.

Qwen coordinates follow the atom order of `Chem.MolFromSmiles(prompt)`, where
the prompt is the original topology SMILES. A graph mismatch is
`bond_topology_mismatch`. Decode does not minimize.

LoQI is the author sampler in
`/mnt/weka/mbedrosian/codex_dir/loqi` (`loqi.ckpt`, `scripts/conf/loqi/loqi.yaml`,
25 discrete diffusion steps, `add_hs=True`, stereo bonds on). The druglike
adapter's AIMNet optimization and iRMSD pruning are not used. Sampling is
still a 25-step diffusion integration. The stored coordinates are raw
generator output without post-generation physical-energy minimization.

LoQI coordinates use the `Chem.AddHs` atom order: heavy atoms in prompt order,
then hydrogens. The adaptive sampler's random window is not used for the
pilot, because `torch.randint` inside `AdaptiveBatchSampler` changes batch
membership. Repeated copies of one topology are batched directly. The
documented capacity formula is still applied:

```text
effective_batch_size = floor(reference_batch_size * (reference_size / n_atoms) ** 2)
```

with `reference_size` 50, then clipped to a recorded maximum. This changes
batch grouping relative to the random adaptive window. It does not change the
`model.sample` diffusion update.

Qwen's transformers 5 build rejects a `generator` argument on `model.generate`.
Each batch is seeded with `torch.manual_seed` and `torch.cuda.manual_seed_all`,
which is how the historical CASF inference script seeds sampling.

Attempt seeds are SHA-256 of

```text
{global_seed}|{method}|{topology_id}|{attempt_index}
```

interpreted as a big-endian uint64 from the first 8 digest bytes. `global_seed`
is `chembl34-pilot-v1`. Batched sampling consumes one torch generator per
batch, seeded from the ordered per-attempt seeds and the batch length. The
same batch size and attempt alignment are required to reproduce coordinates.
Attempt index 3 failing does not cause attempt 4 to be dropped or replaced.

## Storage

Canonical shards live outside git under `CASF_PILOT_DATA_ROOT`
(default `/mnt/weka/mbedrosian/data/chembl34_conformer_pilot`). Library
functions take paths as arguments. SDF is an inspection export only.

The primary layout is lossless float32 coordinates in completed shards.
A second columnar npz layout is written by the storage benchmark. QC flags
are a sidecar. QC does not rewrite coordinates.

## What this pilot does not claim

The historical generator drops SMILES mismatches and parse failures and keeps
only the molecules that decoded. This pilot keeps every attempt index.
Internal Qwen token sampling and LoQI's 25-step diffusion are part of
generation. Neither is an MMFF or AIMNet minimization step after generation.
