"""RDKit descriptors and eligibility for one ChEMBL3D index row."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casf_benchmark.generation.conformer_sets import get_rotatable_torsions
from casf_benchmark.pilot.identity import IdentifierError, chembl_parent_and_state, topology_id

# Same element set as megalodon.inference.validation.SUPPORTED_ELEMENTS.
SUPPORTED_ELEMENTS = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Br", "I", "Se"}
)
ROTATABLE_BOND_DEFINITION = (
    "unique bonds matched by SMARTS [!$(*#*)&!D1]-!@[!$(*#*)&!D1] "
    "via casf_benchmark.generation.conformer_sets.get_rotatable_torsions "
    "on the heavy-atom RDKit molecule"
)
MACROCYCLE_DEFINITION = "SSSR ring with 12 or more atoms"
SOURCE_RELEASE = "ChEMBL34"


@dataclass(frozen=True)
class TargetRecord:
    topology_id: str
    group: str
    mol_id: str
    chembl_id: str
    parent_id: str
    state_id: str
    isomeric_smiles: str
    original_topology_smiles: str
    formal_charge: int
    heavy_atom_count: int
    total_atom_count: int
    rotatable_bond_count: int
    index_rotatable_bond_count: int
    ring_count: int
    max_ring_size: int
    macrocycle: int
    stereocenter_count: int
    index_conformer_count: int
    prompt_atom_count: int
    smiles_char_length: int
    torsion_atoms: str
    exclusion_reason: str

    @property
    def eligible(self) -> bool:
        return self.exclusion_reason == ""


def _parse_int(value: str | None) -> int | None:
    text = "" if value is None else str(value).strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def describe_index_row(row: dict[str, str]) -> TargetRecord:
    """Describe one index row. Chemical failures become exclusion reasons.

    Missing or delimiter-corrupted ids raise ``IdentifierError`` so the build
    fails instead of sampling around them.
    """
    group = str(row.get("group", "")).strip()
    mol_id = str(row.get("mol_id", "")).strip()
    original = str(row.get("original_topology_smiles", "") or "").strip()
    smiles = str(row.get("isomeric_canonical_smiles", "")).strip()
    stable_id = topology_id(group, mol_id, original)
    chembl_id, parent_id, state_id = chembl_parent_and_state(mol_id)
    index_rotors = _parse_int(row.get("rotatable_bond_count")) or 0
    index_conformers = _parse_int(row.get("conformer_count")) or 0
    index_heavy = _parse_int(row.get("heavy_atom_count"))

    def excluded(reason: str, **overrides: object) -> TargetRecord:
        payload = dict(
            topology_id=stable_id,
            group=group,
            mol_id=mol_id,
            chembl_id=chembl_id,
            parent_id=parent_id,
            state_id=state_id,
            isomeric_smiles=smiles,
            original_topology_smiles=original,
            formal_charge=0,
            heavy_atom_count=index_heavy or 0,
            total_atom_count=0,
            rotatable_bond_count=0,
            index_rotatable_bond_count=index_rotors,
            ring_count=0,
            max_ring_size=0,
            macrocycle=0,
            stereocenter_count=0,
            index_conformer_count=index_conformers,
            prompt_atom_count=0,
            smiles_char_length=len(original),
            torsion_atoms="",
            exclusion_reason=reason,
        )
        payload.update(overrides)
        return TargetRecord(**payload)  # type: ignore[arg-type]

    mol = Chem.MolFromSmiles(original)
    if mol is None:
        return excluded("unparseable_smiles")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return excluded("unparseable_smiles")

    if len(Chem.GetMolFrags(mol)) != 1:
        return excluded("disconnected", heavy_atom_count=mol.GetNumAtoms())

    unsupported = sorted(
        {atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() not in SUPPORTED_ELEMENTS}
    )
    if unsupported:
        return excluded(
            "unsupported_element",
            heavy_atom_count=mol.GetNumAtoms(),
            formal_charge=int(Chem.GetFormalCharge(mol)),
        )
    if any(atom.GetNumRadicalElectrons() > 0 for atom in mol.GetAtoms()):
        return excluded("radical", heavy_atom_count=mol.GetNumAtoms())

    prompt_atoms = mol.GetNumAtoms()
    heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    if index_heavy is not None and index_heavy != heavy:
        return excluded(
            "heavy_atom_count_mismatch",
            heavy_atom_count=heavy,
            prompt_atom_count=prompt_atoms,
        )
    # LoQI constructs its graph from this exact operation. Counting only
    # GetNumImplicitHs misses bracket-declared hydrogens such as [nH] and
    # [NH+], which AddHs materializes as separate atom nodes.
    total = Chem.AddHs(mol).GetNumAtoms()
    torsions = get_rotatable_torsions(mol)
    torsion_atoms = ";".join("-".join(str(index) for index in torsion) for torsion in torsions)
    ring_info = mol.GetRingInfo()
    atom_rings = [list(ring) for ring in ring_info.AtomRings()] if ring_info.NumRings() else []
    max_ring = max((len(ring) for ring in atom_rings), default=0)
    return TargetRecord(
        topology_id=stable_id,
        group=group,
        mol_id=mol_id,
        chembl_id=chembl_id,
        parent_id=parent_id,
        state_id=state_id,
        isomeric_smiles=smiles,
        original_topology_smiles=original,
        formal_charge=int(Chem.GetFormalCharge(mol)),
        heavy_atom_count=heavy,
        total_atom_count=int(total),
        rotatable_bond_count=len(torsions),
        index_rotatable_bond_count=index_rotors,
        ring_count=len(atom_rings),
        max_ring_size=int(max_ring),
        macrocycle=int(max_ring >= 12),
        stereocenter_count=int(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
        index_conformer_count=index_conformers,
        prompt_atom_count=int(prompt_atoms),
        smiles_char_length=len(original),
        torsion_atoms=torsion_atoms,
        exclusion_reason="",
    )


def empty_identifier(row: dict[str, str]) -> bool:
    try:
        topology_id(
            str(row.get("group", "")),
            str(row.get("mol_id", "")),
            str(row.get("original_topology_smiles", "")),
        )
    except IdentifierError:
        return True
    return False
