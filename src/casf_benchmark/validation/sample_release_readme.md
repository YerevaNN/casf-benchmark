# ChEMBL34 Qwen and LoQI conformers, 10% sample with coverage supplement

This release contains {count:,} unminimized conformers for {n:,} molecules.
The 10% draw sampled valid conformers separately from each generator. It contains
{base:,} rows. The last part adds one valid conformer for each of {extra:,}
previously missing eligible molecules. Use the original draw alone for
conformer-level estimates at the original sampling proportions. Keep the
supplement for full molecule coverage. The selection seeds and source hashes
are in `dataset.json` and `plan.json`.

## Files and joins

- `molecules.parquet` has one row per sampled `ligand_id`. The canonical
  isomeric input SMILES is `parent_smiles`. Descriptors include molecular
  weight (Da), estimated logP, TPSA (Å²), hydrogen-bond donors and acceptors,
  strict rotatable bonds, ring count, fraction sp³, Murcko scaffold, acyclic
  flag, total atom count including H, and heavy atom count.
- `conformers/part-*.parquet` preserves the v2 rows, float32 `xyz` (Å),
  source and attempt IDs, seeds, atom counts and all 16 validation checks.
  Qwen usually omits hydrogens. LoQI includes them. Use the atom order
  of each row's `mol_block`, which is a 2D MOL template. The 2D drawing
  serves only to encode the structure. Replace it with `xyz` to get the pose.
- `properties/part-*.parquet` matches each conformer part by filename and
  row order. Join by **(`ligand_id`, `generator`, `attempt_id`)** if rows
  have been reordered or filtered. `is_supplement` identifies the extra draw.
- `stereo_review.parquet` has the same three keys for the targeted audit below.

## Shape and energy

Shape uses heavy atoms with atomic masses. The radius of gyration is in Å,
principal moments of inertia in Da Å² and normalized ratios are dimensionless.
`mmff94s_kcal_mol` is a single-point force-field energy. The common protocol
removed and rebuilt hydrogen positions on a temporary copy, kept all heavy
atom coordinates fixed, used a nonbonded threshold of 100 and ignored
interfragment interactions. There was no minimization. All saved XYZ,
including generated hydrogen positions, are unchanged. Compare energies
within the same molecular identity. Scores are available for {scored:,}
rows. The other {unscored:,} energies are null with a reason in
`energy_status`. No rows were dropped.

## Stereochemistry and verification

All rows passed the original structural validation, including the PoseBusters
tetrahedral and double-bond checks. Those flags are preserved. We checked
each template against the parent after removing ordinary hydrogens and
canonicalizing with RDKit. We repaired {fixed:,} generator-specific templates
affecting {changed:,} rows. This included revising wedge annotations and,
where needed, redrawing the 2D structure. We verified the indexed atoms,
bonds and stereochemistry by reading the corrected MOL text back. The XYZ
values for every row were checked byte for byte against the v2 sample.

The targeted audit covers {reviewed:,} rows whose original template SMILES
differed textually from the input. `mol_block_repaired` distinguishes edits
from equivalent structures, and `layout` describes the 2D depiction.
`xyz_matches_parent_rdkit` uses RDKit AssignStereochemistryFrom3D after
clearing existing stereo, followed by canonical isomeric SMILES comparison.
It skips the InChI standardization used in the original PoseBusters checks.
{diff:,} rows across {diffmol:,} molecules differ under this comparison.
They are retained with their original coordinates. For applications requiring
this stricter match, exclude those keys and independently check any rows
outside the targeted audit. Missing audit rows have no result for this
additional test.

## Read one conformer

Run this example from the extracted directory with PyArrow, NumPy and RDKit.

```python
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem

name = "part-00000.parquet"
def first(folder):
    f = pq.ParquetFile(f"{{folder}}/{{name}}")
    return next(f.iter_batches(batch_size=1)).to_pylist()[0]

row, props = first("conformers"), first("properties")
assert all(row[k] == props[k] for k in ("ligand_id", "generator", "attempt_id"))
parent = pq.read_table("molecules.parquet", columns=["parent_smiles"],
                       filters=[("ligand_id", "=", row["ligand_id"])])
assert len(parent) == 1
mol = Chem.MolFromMolBlock(row["mol_block"], removeHs=False)
assert mol is not None and mol.GetNumAtoms() == len(row["xyz"])
mol.RemoveAllConformers()
conf = Chem.Conformer(mol.GetNumAtoms())
conf.Set3D(True)
conf.SetPositions(np.asarray(row["xyz"], dtype=np.float64))
mol.AddConformer(conf)
print(parent["parent_smiles"][0].as_py(), props["mmff94s_kcal_mol"])
```

Run `sha256sum -c checksums.sha256` in the extracted folder to check the files.

