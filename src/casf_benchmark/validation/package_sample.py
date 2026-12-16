"""Build a portable release from the coverage sample and its aligned properties."""

import argparse
import hashlib
import json
import multiprocessing
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdCoordGen, rdDepictor

from .combine_generations import CHECKS
from .complete_sample_coverage import _manifest
from .normalize_generated_dataset import sha256_file
from .sample_generations import _checked, _xyz_hash

KEYS = ["ligand_id", "generator", "attempt_id"]
SHAPE = ["radius_gyration_A", "pmi1", "pmi2", "pmi3", "npr1", "npr2"]
MOLECULE_COLUMNS = [
    "ligand_id",
    "parent_smiles",
    "total_atom_count",
    "heavy_atom_count",
    "molecular_weight",
    "logp",
    "tpsa_A2",
    "hbd",
    "hba",
    "strict_rotatable_bonds",
    "ring_count",
    "fraction_csp3",
    "murcko_scaffold",
    "acyclic",
]


def _smiles(mol):
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _graph(mol):
    """Compare chemistry by atom index, including explicit hydrogen positions in the order."""
    atoms = [
        (
            a.GetAtomicNum(),
            a.GetIsotope(),
            a.GetFormalCharge(),
            a.GetNumRadicalElectrons(),
            a.GetTotalNumHs(),
        )
        for a in mol.GetAtoms()
    ]
    bonds = sorted(
        (
            tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))),
            b.GetBondTypeAsDouble(),
        )
        for b in mol.GetBonds()
    )
    return atoms, bonds


def _drawings(parent):
    """Try the existing drawing first. These are 2D templates only."""
    yield parent, "original_drawing"
    has_h = parent.GetNumAtoms() != parent.GetNumHeavyAtoms()
    for layout in ("rdkit", "coordgen", "coordgen_all_atoms", "alternate_order"):
        heavy_first = layout != "coordgen_all_atoms"
        mol = Chem.RemoveHs(parent) if heavy_first else Chem.Mol(parent)
        if layout.startswith("coordgen"):
            rdCoordGen.AddCoords(mol)
        elif layout == "alternate_order":
            order = np.random.default_rng(0).permutation(mol.GetNumAtoms())
            mol = Chem.RenumberAtoms(mol, order.tolist())
            rdDepictor.Compute2DCoords(mol)
            mol = Chem.RenumberAtoms(mol, np.argsort(order).tolist())
        else:
            rdDepictor.Compute2DCoords(mol)
        if heavy_first and has_h:
            mol = Chem.AddHs(mol, addCoords=True)
        yield mol, layout


def _encodings(drawing):
    # Some fused centers need two wedges. Bond record order can affect how
    # shared stereo bonds are interpreted. Never reorder the atom records.
    for double_wedge in (False, True):
        mol = Chem.Mol(drawing)
        if double_wedge:
            params = Chem.BondWedgingParameters()
            params.wedgeTwoBondsIfPossible = True
            Chem.WedgeMolBonds(mol, mol.GetConformer(), params)
        block = Chem.MolToMolBlock(mol)
        yield block
        lines = block.splitlines(keepends=True)
        if "V2000" in lines[3]:
            start = 4 + mol.GetNumAtoms()
            end = start + mol.GetNumBonds()
            lines[start:end] = (
                np.random.default_rng(0).permutation(lines[start:end]).tolist()
            )
            yield "".join(lines)


def _repair(old, parent, expected):
    if old.GetConformer().Is3D():
        raise ValueError("Cannot redraw a 3D source template")
    if old.GetNumAtoms() != parent.GetNumAtoms():
        parent = Chem.AddHs(parent)
    match = parent.GetSubstructMatch(old, useChirality=False)
    if not match or len(match) != parent.GetNumAtoms():
        raise ValueError("Template connectivity differs from parent")
    ordered = Chem.RenumberAtoms(parent, list(match))
    ordered.SetProp("_Name", old.GetProp("_Name") if old.HasProp("_Name") else "")
    ordered.AddConformer(old.GetConformer())
    graph = _graph(old)
    if _graph(ordered) != graph:
        raise ValueError("Parent mapping changed the indexed graph")
    for drawing, layout in _drawings(ordered):
        for candidate in _encodings(drawing):
            back = Chem.MolFromMolBlock(candidate, removeHs=False)
            if back is None or _smiles(back) != expected or _graph(back) != graph:
                continue
            stripped = Chem.MolFromMolBlock(candidate)
            if stripped is not None and Chem.MolToSmiles(stripped) == expected:
                return candidate, layout
    raise ValueError("No stereo-preserving MOL encoding found")


def _xyz_match(template, points, expected):
    """Direct RDKit comparison, without the standardization used for PoseBusters."""
    mol = Chem.Mol(template)
    Chem.RemoveStereochemistry(mol)
    conf = mol.GetConformer()
    conf.SetPositions(np.asarray(points, dtype=np.float64))
    conf.Set3D(True)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    return _smiles(mol) == expected


def _fix_group(table, parents):
    blocks = table["mol_block"].chunk(0)
    ids = pc.dictionary_encode(table["ligand_id"].chunk(0))
    if not ids.indices.equals(blocks.indices) or len(ids.dictionary) != len(
        blocks.dictionary
    ):
        raise ValueError("Expected a unique template per ligand in each row group")
    edits, audit = {}, []
    for i, lid in enumerate(ids.dictionary.to_pylist()):
        text = blocks.dictionary[i].as_py()
        old = Chem.MolFromMolBlock(text, removeHs=False)
        if old is None:
            raise ValueError(f"Unreadable MOL block for {lid}")
        actual = _smiles(old)
        parent_text = parents[lid]
        if actual == parent_text:
            continue
        parent = Chem.MolFromSmiles(parent_text)
        expected = _smiles(parent)
        layout = "equivalent"
        if actual != expected:
            try:
                edits[i], layout = _repair(old, parent, expected)
            except ValueError as exc:
                raise ValueError(f"{lid}: {exc}") from exc
        # Stereo perception on conjugated bonds can depend on MOL bond order.
        # Audit the exact record shipped to the reader, including any edits.
        final = Chem.MolFromMolBlock(edits[i], removeHs=False) if i in edits else old
        for j in np.flatnonzero(blocks.indices.to_numpy() == i).tolist():
            matched = _xyz_match(final, table["xyz"][j].as_py(), expected)
            audit.append(
                {
                    **{key: table[key][j].as_py() for key in KEYS},
                    "mol_block_repaired": i in edits,
                    "layout": layout,
                    "xyz_matches_parent_rdkit": matched,
                }
            )
    if edits:
        dictionary = blocks.dictionary.to_pylist()
        for i, value in edits.items():
            dictionary[i] = value
        fixed = pa.DictionaryArray.from_arrays(blocks.indices, pa.array(dictionary))
        table = table.set_column(
            table.schema.get_field_index("mol_block"), "mol_block", fixed
        )
    return table, audit, len(ids.dictionary)


def _validate_properties(table, extra):
    if (
        table["is_supplement"].null_count
        or not pc.all(pc.equal(table["is_supplement"], extra)).as_py()
    ):
        raise ValueError("Wrong supplement marker")
    for name in SHAPE:
        if table[name].null_count or not pc.all(pc.is_finite(table[name])).as_py():
            raise ValueError(f"Missing shape value in {name}")
    energy = table["mmff94s_kcal_mol"]
    status = table["energy_status"]
    if (
        status.null_count
        or not pc.equal(status, "evaluated").equals(pc.is_valid(energy))
        or not pc.all(pc.is_finite(pc.drop_null(energy))).as_py()
    ):
        raise ValueError("Inconsistent energy status")
    return dict(zip(*[c.to_pylist() for c in pc.value_counts(status).flatten()]))


def _part(task):
    source, properties, stage, part, prop_hash, supplement = task
    rel = part["file"]
    dest = stage / rel
    prop_dest = stage / "properties" / dest.name
    src = pq.ParquetFile(pa.BufferReader(_checked(source / rel, part["sha256"])))
    payload = _checked(properties / "sample" / rel, prop_hash)
    prop_dest.write_bytes(payload)
    props = pq.ParquetFile(prop_dest).read(use_threads=False)
    if sha256_file(prop_dest) != prop_hash or len(props) != src.metadata.num_rows:
        raise ValueError(f"Property copy failed for {rel}")
    statuses = _validate_properties(props, rel == supplement)
    writer_options = {
        "compression": "zstd",
        "compression_level": 1,
        "use_dictionary": [
            "ligand_id",
            "generator",
            "run_id",
            "shard_id",
            "mol_block",
            "total_atom_count",
            "coordinate_count",
            "attempt_id",
        ],
        "use_byte_stream_split": ["xyz.list.element.list.element"],
        "dictionary_pagesize_limit": 96 * 1024**2,
    }
    counts, review, xyz_hashes = Counter(), [], []
    offset = checked = 0
    with pq.ParquetWriter(dest, src.schema_arrow, **writer_options) as writer:
        for i in range(src.num_row_groups):
            t = src.read_row_group(i, use_threads=False)
            if any(col.null_count for col in t.columns) or not all(
                pc.all(t[k]).as_py() for k in ["structural_valid", *CHECKS]
            ):
                raise ValueError(f"Incomplete or invalid conformer in {rel}")
            if not t.select(KEYS).equals(props.slice(offset, len(t)).select(KEYS)):
                raise ValueError(f"Property key mismatch in {rel} group {i}")
            for entry in pc.value_counts(t["generator"]).to_pylist():
                counts[entry["values"]] += entry["counts"]
            offset += len(t)
            xyz_hashes.append(_xyz_hash(t))
            t, changes, n = _fix_group(t, PARENTS)
            checked += n
            review.extend(changes)
            writer.write_table(t, row_group_size=len(t))
    if counts != part["counts"]:
        raise ValueError(f"Generator counts changed for {rel}")
    # Re-read source and output. Check all non-template values and the raw
    # float32 bytes, including signed zero, plus the individual XYZ lengths.
    with pq.ParquetFile(dest) as output:
        if output.num_row_groups != src.num_row_groups:
            raise ValueError(f"Row group count changed for {rel}")
        for i in range(src.num_row_groups):
            before = src.read_row_group(i, use_threads=False)
            after = output.read_row_group(i, use_threads=False)
            if (
                not before.drop(["mol_block"]).equals(after.drop(["mol_block"]))
                or _xyz_hash(after) != xyz_hashes[i]
            ):
                raise ValueError(f"Data changed in {rel} group {i}")
            a, b = before["mol_block"].chunk(0), after["mol_block"].chunk(0)
            if not a.indices.equals(b.indices):
                raise ValueError(f"Template order changed for {rel}")
            for j in pc.indices_nonzero(
                pc.not_equal(a.dictionary, b.dictionary)
            ).to_pylist():
                lid = (
                    pc.dictionary_encode(before["ligand_id"].chunk(0))
                    .dictionary[j]
                    .as_py()
                )
                old = Chem.MolFromMolBlock(a.dictionary[j].as_py(), removeHs=False)
                new = Chem.MolFromMolBlock(b.dictionary[j].as_py(), removeHs=False)
                if _graph(old) != _graph(new) or _smiles(new) != _smiles(
                    Chem.MolFromSmiles(PARENTS[lid])
                ):
                    raise ValueError(f"Failed template readback for {lid}")
    return {
        **part,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "properties": str(prop_dest.relative_to(stage)),
        "properties_sha256": prop_hash,
        "energy_status": statuses,
        "templates": checked,
        "xyz_sha256": hashlib.sha256(b"".join(xyz_hashes)).hexdigest(),
    }, review


def _hashes(path):
    if not (path / "COMPLETE").exists():
        raise ValueError(f"Incomplete input {path}")
    return {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (path / "checksums.sha256").read_text().splitlines()
        )
    }


def prepare(source, properties, output, workers):
    global PARENTS
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    RDLogger.DisableLog("rdApp.warning")
    info, hashes = _manifest(source)
    ph = _hashes(properties)
    full = json.loads(_checked(properties / "dataset.json", ph["dataset.json"]))
    aligned = properties / "sample"
    projected = json.loads((aligned / "dataset.json").read_text())
    aligned_hashes = _hashes(aligned)
    if (
        projected["state"] != "complete"
        or projected["sample_sha256"] != hashes["dataset.json"]
        or projected["key"] != KEYS
        or projected["rows"] != info["conformers"]
        or full["validation_profile_sha256"] != info["validation_profile_sha256"]
    ):
        raise ValueError("Incompatible property release")
    if output.exists() or output.with_suffix(".zip").exists() or workers < 1:
        raise ValueError("Need unused destination and positive worker count")
    stage = output.with_name(output.name + ".partial")
    stage.mkdir()
    for folder in ("conformers", "properties"):
        (stage / folder).mkdir()
    (stage / "plan.json").write_bytes(
        _checked(source / "plan.json", hashes["plan.json"])
    )
    data = _checked(properties / "molecules.parquet", ph["molecules.parquet"])
    mols = pq.ParquetFile(pa.BufferReader(data)).read(
        columns=MOLECULE_COLUMNS + ["qwen_valid", "loqi_valid"], use_threads=False
    )
    eligible = pc.greater(pc.add(mols["qwen_valid"], mols["loqi_valid"]), 0)
    mols = mols.select(MOLECULE_COLUMNS).filter(eligible)
    if (
        len(mols) != info["molecules"]
        or any(c.null_count for c in mols.columns)
        or pc.count_distinct(mols["ligand_id"]).as_py() != len(mols)
        or pc.any(pc.equal(mols["parent_smiles"], "")).as_py()
    ):
        raise ValueError("Incomplete parent descriptors")
    dest = stage / "molecules.parquet"
    pq.write_table(mols, dest, compression="zstd", compression_level=4)
    if not pq.ParquetFile(dest).read(use_threads=False).equals(mols):
        raise ValueError("Molecule table failed readback")
    PARENTS = dict(
        zip(mols["ligand_id"].to_pylist(), mols["parent_smiles"].to_pylist())
    )
    del mols, data
    tasks = [
        (
            source,
            properties,
            stage,
            part,
            aligned_hashes[part["file"]],
            info["supplement"]["file"],
        )
        for part in info["files"]
    ]
    parts, review, statuses = [], [], Counter()
    # Share the read-only parent lookup via copy-on-write on the Linux compute node.
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for result, rows in pool.map(_part, tasks):
            parts.append(result)
            review.extend(rows)
            statuses.update(result["energy_status"])
            print(
                f"Verified {result['file']} with {result['templates']} templates",
                flush=True,
            )
    seen = pa.concat_arrays(
        [
            pc.unique(
                pq.ParquetFile(stage / part["file"]).read(
                    columns=["ligand_id"], use_threads=False
                )[0]
            )
            for part in parts
        ]
    )
    if (
        pc.count_distinct(seen).as_py() != len(PARENTS)
        or sum(statuses.values()) != info["conformers"]
    ):
        raise ValueError("Incomplete molecule or property coverage")
    audit = pa.Table.from_pylist(
        review,
        schema=pa.schema(
            [
                ("ligand_id", pa.string()),
                ("generator", pa.string()),
                ("attempt_id", pa.uint32()),
                ("mol_block_repaired", pa.bool_()),
                ("layout", pa.string()),
                ("xyz_matches_parent_rdkit", pa.bool_()),
            ]
        ),
    )
    pq.write_table(audit, stage / "stereo_review.parquet", compression="zstd")
    if not pq.read_table(stage / "stereo_review.parquet").equals(audit):
        raise ValueError("Stereo audit failed readback")
    repaired = [r for r in review if r["mol_block_repaired"]]
    differences = [r for r in review if not r["xyz_matches_parent_rdkit"]]
    info.update(
        files=parts,
        energy_status=dict(statuses),
        energy_protocol=full["protocol"]["energy"],
        rdkit=rdkit.__version__,
        pyarrow=pa.__version__,
        source_sample=source.name,
        source_manifest_sha256=hashes["dataset.json"],
        source_properties=properties.name,
        source_properties_sha256=ph["dataset.json"],
        property_key=KEYS,
        templates_checked=sum(r["templates"] for r in parts),
        templates_repaired=len({(r["ligand_id"], r["generator"]) for r in repaired}),
        conformers_repaired=len(repaired),
        reviewed_conformers=len(review),
        rdkit_xyz_differences=len(differences),
        rdkit_xyz_difference_molecules=len({r["ligand_id"] for r in differences}),
    )
    (stage / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "files"}), flush=True)


def _publish(output):
    stage = output.with_name(output.name + ".partial")
    target = output.with_suffix(".zip")
    temporary = target.with_suffix(".zip.partial")
    if output.exists() or target.exists():
        raise FileExistsError(output)
    info = json.loads((stage / "dataset.json").read_text())
    expected = {Path(f["file"]): f["sha256"] for f in info["files"]}
    expected.update(
        {Path(f["properties"]): f["properties_sha256"] for f in info["files"]}
    )
    template = Path(__file__).with_name("sample_release_readme.md").read_text()
    scored = info["energy_status"]["evaluated"]
    readme = template.format(
        count=info["conformers"],
        n=info["molecules"],
        base=info["conformers"] - info["supplement"]["rows"],
        extra=info["supplement"]["rows"],
        scored=scored,
        unscored=info["conformers"] - scored,
        fixed=info["templates_repaired"],
        changed=info["conformers_repaired"],
        reviewed=info["reviewed_conformers"],
        diff=info["rdkit_xyz_differences"],
        diffmol=info["rdkit_xyz_difference_molecules"],
    )
    (stage / "README.md").write_text(readme)
    (stage / "COMPLETE").touch()
    for name in (
        "molecules.parquet",
        "stereo_review.parquet",
        "dataset.json",
        "plan.json",
        "README.md",
        "COMPLETE",
    ):
        expected[Path(name)] = sha256_file(stage / name)
    manifest = stage / "checksums.sha256"
    manifest.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(expected.items()))
    )
    expected[Path(manifest.name)] = sha256_file(manifest)
    if {p.relative_to(stage) for p in stage.rglob("*") if p.is_file()} != set(expected):
        raise ValueError("Unexpected files in package")
    # Parquet pages are already compressed. Keep the ZIP seekable.
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for i, name in enumerate(sorted(expected)):
            src = stage / name
            entry = zipfile.ZipInfo.from_file(src, arcname=str(output.name / name))
            with src.open("rb") as reader, archive.open(entry, "w") as writer:
                shutil.copyfileobj(reader, writer, length=4 * 1024**2)
            if i % 40 == 0:
                print("Archived", i, "of", len(expected), flush=True)
    with zipfile.ZipFile(temporary) as archive:
        if len(archive.infolist()) != len(expected):
            raise ValueError("Archive file count mismatch")
        for i, (name, digest) in enumerate(sorted(expected.items())):
            h = hashlib.sha256()
            with archive.open(str(output.name / name)) as handle:
                while block := handle.read(4 * 1024**2):
                    h.update(block)
            if h.hexdigest() != digest:
                raise ValueError(f"Archive checksum failed for {name}")
            if i % 40 == 0:
                print("Verified", i, "of", len(expected), flush=True)
    checksum = sha256_file(temporary)
    stage.rename(output)
    temporary.rename(target)
    target.with_suffix(".zip.sha256").write_text(f"{checksum}  {target.name}\n")
    print(target, target.stat().st_size, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--properties", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stage", choices=["prepare", "publish", "both"], default="both"
    )
    args = parser.parse_args()
    if args.stage != "publish":
        if args.source is None or args.properties is None:
            parser.error("Preparing a release requires --source and --properties")
        prepare(args.source, args.properties, args.output, args.workers)
    if args.stage != "prepare":
        _publish(args.output)


if __name__ == "__main__":
    main()
