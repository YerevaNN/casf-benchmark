import importlib.util
import os
from pathlib import Path
import subprocess


MODULE = Path(__file__).parents[2] / "scripts" / "b200_final_generation" / "prepare.py"
SPEC = importlib.util.spec_from_file_location("final_prepare", MODULE)
prepare = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(prepare)


def test_deployment_pins_final_budgets_and_v22():
    repo = Path(__file__).parents[2]
    deployment = prepare.load_deployment(
        repo / "deployment" / "final_generation" / "qwen_v22_8xb200.yaml"
    )
    assert deployment["generation"]["world_size"] == 8
    assert deployment["generation"]["budgets_by_strict_rotatable_bonds"] == {
        "0-2": 10,
        "3": 100,
        "4": 800,
        "5+": 1000,
    }
    assert deployment["index"] == {
        "version": "chembl34-parent-isomeric-explicit-encodable-stereo-v4",
        "qwen_input": "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/generation_smiles_qwen_compatible.smi",
        "molecules": 1763929,
        "line_format": "<canonical isomeric SMILES> <resolved_id>",
        "sha256": "dad7e67a62745b71065a9881614f860183be072d04b0ab54d80d90c11c54f91e",
        "resolved_id_prefix": "ch34_",
        "retain_resolved_id_with_every_conformer": True,
        "rdkit_version": "2026.09.2",
        "legacy_stereo_perception": False,
        "remove_explicit_hydrogens": False,
        "complete_master_structures": 1769245,
        "qwen_incompatible_omissions": 5316,
        "assigned_stereo_note": "Selected stereo is deterministic and reproducible; newly assigned stereo is not claimed to be experimentally confirmed.",
        "compatibility_note": "Omitted structures have stereochemistry that the current Qwen/FSQ vocabulary cannot represent; no stereochemistry was removed to force compatibility.",
        "documentation": "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/README.txt",
        "checksums_manifest": "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/checksums.sha256",
    }
    assert deployment["campaign"] == {
        "path": "/mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo",
        "sha256": "abdd7f7e039db0896a474090c7f42e57b75c87184754c7a20cd1f4cb3fb90630",
        "jobs": 66,
        "attempts": 1272210150,
    }


def test_stage_exports_exact_documented_v22_sources(tmp_path):
    repo = Path(__file__).parents[2]
    manifest = prepare.stage_v22(repo, tmp_path / "v22")
    assert manifest["source_commit"] == prepare.V22_COMMIT
    assert manifest["files"]["core.py"] == "d8b816a677ca68a1616dbc8a31edcc38e9585d755fb471f24d66e10c29718654"
    assert manifest["files"]["models.py"] == "16bf0e9bcb284b4e36fa2d9ef7af5aa77fef16c598a305c8193401e2464d17c6"


def test_firebird_environment_routes_native_caches_to_qualified_shared_tree(tmp_path):
    repo = Path(__file__).parents[2]
    project = tmp_path / "project"
    checkout = project / "repo"
    checkout.mkdir(parents=True)
    toolchain = project / "toolchain"
    for relative in ("usr/bin/gcc-13", "usr/bin/g++-13", "bin/nvcc"):
        path = toolchain / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to("/usr/bin/true")
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    findmnt = mock_bin / "findmnt"
    findmnt.write_text('#!/bin/bash\nprintf "%s\\n" "$5"\n')
    findmnt.chmod(0o755)
    env = {**os.environ, "CASF_PROJECT_ROOT": str(project), "CASF_REPO_ROOT": str(checkout),
           "CASF_TOOLCHAIN_ROOT": str(toolchain), "CASF_CUDA_TOOLCHAIN_ROOT": str(toolchain),
           "PATH": f"{mock_bin}:{os.environ['PATH']}"}
    for name in ("CASF_LIBRARY_CACHE_ROOT", "CASF_V22_STAGE_ROOT"):
        env.pop(name, None)
    output = subprocess.check_output([
        "bash", "-c", 'source "$1"; printf "%s\\n" "$FLASHINFER_WORKSPACE_BASE" "$TORCH_EXTENSIONS_DIR"',
        "bash", str(repo / "scripts/b200_final_generation/firebird_env.sh"),
    ], env=env, text=True)
    cache = project / "experiments/qwen-paper-throughput-v1/cache"
    assert output.splitlines() == [str(cache / "flashinfer"), str(cache / "torch-extensions")]
