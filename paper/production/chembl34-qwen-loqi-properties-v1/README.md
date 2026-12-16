# ChEMBL34 Qwen and LoQI properties

Use this directory when `COMPLETE` exists. Each conformer row corresponds to a structurally valid source attempt. Input coordinates and validation flags remain in the original combined index. No minimization or energy-based filtering is applied.

- `config.json` records the source, software versions, energy protocol and work distribution. The frozen Python modules and Slurm entry point are in `code/`.
- `conformers/*.parquet` contains per-attempt descriptors. Join on the full key `(ligand_id, generator, attempt_id)`. The file stem is the source shard ID. Missing or failed energies remain null with an explicit `energy_status`. All valid source rows remain in the table.
- `ensembles/*.parquet` records per-source molecule counts, template identity, the lowest scored energy, and whether the calculation fell back to individual fields.
- `molecules.parquet` covers every parent, including those without valid attempts. Its 2D descriptors are calculated on the Qwen source's canonical isomeric input SMILES. Molecular weight is in Da, TPSA in square ångströms, and logP is RDKit Crippen logP. The Murcko scaffold is empty for an acyclic input.
- `identity_review.parquet` lists parents whose stored generator templates differ from one another or the original input after ordinary hydrogen removal and canonicalization. Review these before comparing sources. The source's validation results are unchanged.
- `sample/conformers/` is a separate projection onto the portable 10% sample with its coverage supplement. Wait for `sample/COMPLETE`. Part filenames and row order correspond to the sample, including `is_supplement` for the additional part. Join molecule properties by ligand ID.
- `dataset.json` contains reconciled counts. Check the full tables using `sha256sum -c checksums.sha256` in this directory. The sample has its own checksums.

## Physical quantities

Radius of gyration is in ångströms. The three mass-weighted principal moments of inertia are in Da Å². The normalized principal ratios are dimensionless. Shape uses heavy atoms only.

`mmff94s_kcal_mol` is a single-point energy on a temporary structure. Both generators use the same RDKit RemoveHs and AddHs(addCoords=True) protocol to standardize hydrogen placement. The generated heavy-atom positions stay fixed. The source's explicit hydrogen coordinates remain available in the original files. Scores therefore describe the common hydrogen preparation. No additional geometry is saved. The field uses a nonbonded threshold of 100 and ignores interfragment interactions.

For within-molecule relative energies, subtract `pool_min_kcal_mol` after joining the molecule table. The minimum is over the full valid pool and is null when source identities differ or no score is available. It is an observed minimum. For sample-only statistics recompute the minimum within the chosen sample. Compare energies only within the same molecular identity. The source-specific minima are also available for review.
