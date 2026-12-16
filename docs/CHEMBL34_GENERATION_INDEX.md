# ChEMBL 34 generation index

## Purpose

This index is the frozen ligand population for raw conformer generation with
Qwen 1.7B FSQ and LoQI. It is not a list of ChEMBL assay rows and it does not
reproduce ChEMBL3D stereoisomer enumeration.

One candidate is one ChEMBL 34 standardized parent structure. Submitted salts,
solvates, and alternative forms are resolved through `molecule_hierarchy`.
Accepted parents are then deduplicated by RDKit canonical isomeric SMILES. The
SMILES contain implicit hydrogens. No Flipper expansion, pKa enumeration, 3D
minimization, energy ranking, or lowest-energy selection is performed here.

The frozen full build is at:

```text
/mnt/weka/mbedrosian/data/chembl_34/generation_index_v1
```

## Which file the generators should read

Use `generation_smiles.smi` for the fastest streaming input. It has no header
and exactly two tab-separated fields per line:

```text
canonical_isomeric_smiles<TAB>ligand_id
```

The lines are ordered by heavy-atom count, then Qwen FSQ token count, then the
stable ligand ID. This ordering is intentional: adjacent ligands have similar
sizes and can be bucketed into efficient GPU batches. Do not use the line number
as molecular identity. Use `ligand_id`, which is derived from the first 96 bits
of SHA-256 over the canonical isomeric SMILES; the full hash is in the master
index.

A minimal reader is:

```python
from pathlib import Path

index_path = Path(
    "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v1/generation_smiles.smi"
)

with index_path.open("r", encoding="utf-8") as handle:
    for line in handle:
        smiles, ligand_id = line.rstrip("\n").split("\t")
        # Submit `smiles` to the selected generator and keep `ligand_id` in
        # every output shard and checkpoint.
```

Use `generation_index.csv.gz` when the scheduler also needs descriptors,
stereo status, ChEMBL provenance, or tiering fields. Python, pandas, and Polars
can read this file directly without manual decompression. Important columns are:

- `generation_index`: zero-based size-sorted row number; useful for sharding,
  but not a stable identity.
- `ligand_id`: stable identity shared by Qwen and LoQI outputs.
- `canonical_isomeric_smiles`: the exact generator input.
- `representative_chembl_id`: one parent ID associated with the structure.
- `chembl_parent_count`: number of distinct parent IDs collapsed onto this
  exact SMILES.
- `heavy_atom_count`, `total_atom_count_with_hydrogen`,
  `rotatable_bond_count`, and `qwen_fsq_token_count`: batching and tiering
  fields.
- `stereo_status`: `none`, `fully_specified`, `partially_specified`, or
  `unspecified`. Recorded stereo is preserved; unspecified stereo is not
  invented.
- `chembl_activity_count`: activity rows across all salt/form records in every
  collapsed parent family. Activity was annotated, not used as a selection
  filter.

## Full-build definition and counts

The source is the official ChEMBL 34 SQLite release with archive SHA-256:

```text
7d40409e4f31440674a79e26db628015e82b85b056a7d8234efe9c95b6cbd8e7
```

Selection is deliberately broader than a Rule-of-Five screen:

- ChEMBL `molecule_type = Small molecule`
- parent `structure_type` is `MOL` or `BOTH`
- one connected component
- elements supported by both current inference pipelines
- no radicals
- LoQI-supported per-atom formal charge
- 5–70 heavy atoms
- no more than 20 strict RDKit rotatable bonds
- molecular weight no more than 1000
- no more than 255 atoms after LoQI adds hydrogens
- every serialized token exists in the exact Qwen FSQ vocabulary
- no more than 218 Qwen FSQ codec tokens

QED, cLogP, TPSA, and Rule-of-Five violations are annotations only.

The complete build produced:

| Quantity | Count |
|---|---:|
| Parent-level small-molecule candidates with structures | 1,814,406 |
| Eligible ChEMBL parent rows | 1,780,703 |
| Unique generator ligand SMILES | 1,780,588 |
| Exact canonical duplicates collapsed | 115 |
| Excluded parent rows | 33,703 |

Exclusion counts:

| Reason | Count |
|---|---:|
| More than 70 heavy atoms | 17,012 |
| More than 20 rotatable bonds | 13,542 |
| Disconnected parent structure | 1,785 |
| Molecular weight above 1000 | 454 |
| Radical | 395 |
| Fewer than 5 heavy atoms | 199 |
| Token absent from Qwen FSQ vocabulary | 175 |
| Unsupported element | 139 |
| Unparseable SMILES | 2 |

## Output contract for conformer generation

Both generators must retain the same `ligand_id`. Every generated geometry
should also carry:

- `generator`: for example `qwen_1p7b_fsq` or `loqi`
- `attempt_index`: zero-based within `(ligand_id, generator)`
- the exact input SMILES or its SHA-256
- generator/model checkpoint identity
- seed and generation configuration
- atom-order convention and whether hydrogen coordinates are present
- raw generation status or failure reason

The common stored geometry should be heavy-atom-only unless a separate,
explicitly labeled hydrogen-expanded view is required. Qwen FSQ is already
heavy-atom-based. LoQI may add hydrogens internally, but its result should be
projected back to the canonical heavy-atom order before writing the common
dataset. Qwen and LoQI conformers for the same ligand may live in separate
shards; they do not need to be appended into one monolithic SDF as long as the
manifest keys above are preserved.

## Audit files

- `chembl34_generation_index.sqlite`: canonical master database with `ligands`,
  `parent_aliases`, `exclusions`, and `metadata` tables.
- `parent_aliases.csv.gz`: every accepted ChEMBL parent-to-ligand mapping,
  including family record/activity counts.
- `exclusions.csv.gz`: every rejected parent and its explicit reason.
- `selection_policy.yaml`: the exact chemistry and model-domain thresholds.
- `qwen_fsq_vocab.json`: the exact vocabulary checked during construction.
- `build_summary.json`: counts, distributions, source/code provenance, sizes,
  and SHA-256 checksums for all material files.

## Rebuild command

Run from this repository with the virtual environment activated:

```bash
casf-build-chembl34-index \
  --source-db /mnt/weka/mbedrosian/data/chembl_34/chembl_34/chembl_34_sqlite/chembl_34.db \
  --output-dir /mnt/weka/mbedrosian/data/chembl_34/generation_index_v1 \
  --qwen-vocab-source /mnt/weka/vtarasov/code/3DMolGen/src/molgen3D/data_processing/smiles_encoder_decoder_fsq.py \
  --workers 32
```

The builder refuses to replace an existing output directory. Choose a new
versioned destination when the policy, RDKit version, source release, or model
vocabulary changes.
