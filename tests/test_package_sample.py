import hashlib
import json
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casf_benchmark.validation import package_sample as pkg
from casf_benchmark.validation.combine_generations import CHECKS, PROFILE_HASH


def _fixture(explicit):
    ref = Chem.AddHs(Chem.MolFromSmiles("C[C@H](F)CO"))
    assert AllChem.EmbedMolecule(ref, randomSeed=173) == 0
    if not explicit:
        ref = Chem.RemoveHs(ref)
    ref = Chem.RenumberAtoms(ref, list(range(ref.GetNumAtoms()))[::-1])
    xyz = ref.GetConformer().GetPositions().astype(np.float32)
    parent = pkg._smiles(ref)
    old = Chem.Mol(ref)
    Chem.RemoveStereochemistry(old)
    old.RemoveAllConformers()
    block = Chem.MolToMolBlock(old)
    mirrored = xyz.copy()
    mirrored[:, 0] *= -1
    coords = np.stack([xyz, mirrored])
    points = pa.FixedSizeListArray.from_arrays(pa.array(coords.ravel()), 3)
    n = ref.GetNumAtoms()
    table = pa.table(
        {
            "ligand_id": ["test", "test"],
            "generator": ["loqi", "loqi"],
            "attempt_id": pa.array([1, 3], type=pa.uint32()),
            "coordinate_count": pa.array([n, n], type=pa.int32()),
            "total_atom_count": [Chem.AddHs(ref).GetNumAtoms()] * 2,
            "run_id": ["run"] * 2,
            "shard_id": ["shard"] * 2,
            **{k: [True, True] for k in ["structural_valid", *CHECKS]},
            "mol_block": pa.array([block] * 2).dictionary_encode(),
            "xyz": pa.ListArray.from_arrays(
                pa.array([0, n, 2 * n], type=pa.int32()), points
            ),
        }
    )
    return parent, table


@pytest.mark.parametrize("explicit", [False, True])
def test_stereo_repair_preserves_order_and_xyz_and_detects_mirror(explicit):
    parent, source = _fixture(explicit)
    result, audit, checked = pkg._fix_group(source, {"test": parent})
    assert checked == 1
    assert [row["xyz_matches_parent_rdkit"] for row in audit] == [True, False]
    assert all(row["mol_block_repaired"] for row in audit)
    assert pkg._xyz_hash(result) == pkg._xyz_hash(source)
    old, new = [
        Chem.MolFromMolBlock(t["mol_block"][0].as_py(), removeHs=False)
        for t in (source, result)
    ]
    assert pkg._smiles(new) == parent
    assert pkg._graph(old) == pkg._graph(new)
    assert pkg._fix_group(result, {"test": parent})[1] == []
    with pytest.raises(ValueError, match="connectivity"):
        pkg._fix_group(result, {"test": "CCCC"})


def _properties(t):
    return pa.table(
        {
            **{k: t[k] for k in pkg.KEYS},
            **{k: [0.1, 0.2] for k in pkg.SHAPE},
            "mmff94s_kcal_mol": [12.0, None],
            "energy_status": ["evaluated", "missing_parameters"],
            "is_supplement": [True, True],
        }
    )


def test_missing_energy_is_explicit():
    _, t = _fixture(True)
    scores = _properties(t)
    assert pkg._validate_properties(scores, True) == {
        "evaluated": 1,
        "missing_parameters": 1,
    }
    bad = scores.set_column(
        scores.schema.get_field_index("energy_status"),
        "energy_status",
        pa.array(["evaluated", "evaluated"]),
    )
    with pytest.raises(ValueError, match="energy"):
        pkg._validate_properties(bad, True)


def _seal(folder, meta):
    (folder / "dataset.json").write_text(json.dumps(meta))
    (folder / "COMPLETE").touch()
    (folder / "checksums.sha256").write_text(
        "".join(
            f"{pkg.sha256_file(f)}  {f.relative_to(folder)}\n"
            for f in folder.rglob("*")
            if f.is_file()
        )
    )


def test_build_archive(tmp_path):
    source, props, output = [
        tmp_path / name for name in ["sample", "properties", "out"]
    ]
    rel = "conformers/part-00000.parquet"
    (source / "conformers").mkdir(parents=True)
    (props / "sample/conformers").mkdir(parents=True)
    parent, t = _fixture(True)
    pq.write_table(t, source / rel)
    (source / "plan.json").write_text("{}")
    metadata = {
        "state": "complete",
        "validation_profile_sha256": PROFILE_HASH,
        "checks": CHECKS,
    }
    _seal(
        source,
        {
            **metadata,
            "conformers": 2,
            "molecules": 1,
            "supplement": {"file": rel, "rows": 2},
            "files": [
                {
                    "file": rel,
                    "counts": {"loqi": 2},
                    "sha256": pkg.sha256_file(source / rel),
                }
            ],
        },
    )
    mols = pa.table(
        {
            **{k: [1, 2] for k in pkg.MOLECULE_COLUMNS},
            "ligand_id": ["test", "absent"],
            "parent_smiles": [parent, "CC"],
            "qwen_valid": [0, 0],
            "loqi_valid": [2, 0],
        }
    )
    pq.write_table(mols, props / "molecules.parquet")
    _seal(props, {**metadata, "protocol": {"energy": {}}})
    pq.write_table(_properties(t), props / "sample" / rel)
    _seal(
        props / "sample",
        {
            "sample_sha256": pkg.sha256_file(source / "dataset.json"),
            "state": "complete",
            "rows": 2,
            "key": pkg.KEYS,
        },
    )
    pkg.prepare(source, props, output, 1)
    pkg._publish(output)
    assert pq.read_table(output / "molecules.parquet")["parent_smiles"].to_pylist() == [
        parent
    ]
    assert pkg._xyz_hash(pq.read_table(output / rel)) == pkg._xyz_hash(t)
    assert pq.read_table(output / "properties/part-00000.parquet").equals(
        _properties(t)
    )
    with zipfile.ZipFile(output.with_suffix(".zip")) as archive:
        assert archive.testzip() is None
        assert archive.read("out/" + rel) == (output / rel).read_bytes()
        for line in archive.read("out/checksums.sha256").decode().splitlines():
            digest, name = line.split("  ")
            assert hashlib.sha256(archive.read("out/" + name)).hexdigest() == digest
