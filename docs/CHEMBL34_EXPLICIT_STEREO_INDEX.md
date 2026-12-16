# ChEMBL 34 deterministic explicit-stereo generation index

## Scope and scientific meaning

The production derivative is
`chembl34-parent-isomeric-explicit-encodable-stereo-v4`. It preserves every
stereochemical assignment already present in ChEMBL and uses RDKit
`EnumerateStereoisomers` to select exactly one reproducible representative for
each missing, distinct, round-trippable isomeric-SMILES choice.

The selected representative is **not claimed to be the experimentally correct,
bioactive, or naturally occurring stereoisomer**. Missing source stereo contains
no information from which RDKit could infer that. The assignment exists only to
give Qwen and LoQI one fully determined generator topology per input.

The official ChEMBL 34 SQLite source already exists locally at:

```text
/mnt/weka/mbedrosian/data/chembl_34/chembl_34/chembl_34_sqlite/chembl_34.db
```

It contains standardized molfiles, canonical SMILES, and InChI. An audit of
20,000 ambiguous index records found no additional specified stereo in the
molfile compared with the canonical SMILES. The derivative therefore needs only
the frozen v1 index; it does not download ChEMBL again.

## Selection algorithm

For every ambiguous source SMILES:

1. Parse and canonicalize with the frozen RDKit environment.
2. Preserve every specified atom and double-bond assignment.
3. Enumerate only unassigned stereochemistry.
4. Select one candidate using a SHA-256-derived deterministic seed.
5. Reparse and repeat to expose stereo dependencies revealed by earlier choices.
6. Keep the candidate with the fewest residual potential centers, using canonical
   isomeric SMILES as the deterministic tie-breaker.
7. Recheck the exact Qwen FSQ vocabulary and token-length limit.
8. Derive the new ligand ID from SHA-256 of the resolved canonical isomeric
   SMILES and deduplicate exact resolved collisions.

Stereo is never removed to force Qwen compatibility. Instead, the master index
stores `qwen_fsq_eligible` and the exact unsupported tokens, and exports a
separate `generation_smiles_qwen_compatible.smi` view.

Stereo-defining explicit hydrogens are retained when required, including for
primary-imine E/Z. RDKit also reports a very small set of potential centres for
which it cannot generate a distinct, round-trippable stereoisomer, such as
symmetric guanidines and unsupported low-coordinate P/As/Si cases. Adding `@`
to these is not a valid fix because RDKit discards the assignment on read-back.
They remain in the index and are recorded in
`residual_nonrepresentable_stereo` and
`residual_nonrepresentable_details`. Every SMILES-encodable stereo choice is
assigned.

## Output contract

The generator reads:

```text
generation_smiles.smi
```

Each line remains:

```text
resolved_canonical_isomeric_smiles<TAB>resolved_ligand_id
```

The v4 SQLite `ligands` table additionally includes:

- `qwen_fsq_eligible`
- `qwen_unsupported_tokens`
- `explicit_hydrogen_atoms`
- `encodable_stereo_complete`
- `residual_nonrepresentable_stereo`
- `residual_nonrepresentable_details`

`source_record_mapping.csv.gz` maps every v1 ligand ID and SMILES to its v4
ligand ID and SMILES. Keep it when joining generated conformers back to the
original ChEMBL parent index. Exact resolved duplicates may collapse in the
ligand table, but the mapping retains every source record.

## Rebuild command

```bash
python -m casf_benchmark.cli.complete_chembl34_stereo_strict \
  --source-index-dir /mnt/weka/mbedrosian/data/chembl_34/generation_index_v1 \
  --output-dir /mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo \
  --workers 32
```

The command refuses to overwrite either the source index or an existing output
directory. It writes to a hidden build directory and publishes only after the
full source-to-output read-back audit, SQLite integrity check, and checksums
succeed.
