import importlib.util
from pathlib import Path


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


def test_stage_exports_exact_documented_v22_sources(tmp_path):
    repo = Path(__file__).parents[2]
    manifest = prepare.stage_v22(repo, tmp_path / "v22")
    assert manifest["source_commit"] == prepare.V22_COMMIT
    assert manifest["files"]["core.py"] == "d8b816a677ca68a1616dbc8a31edcc38e9585d755fb471f24d66e10c29718654"
    assert manifest["files"]["models.py"] == "16bf0e9bcb284b4e36fa2d9ef7af5aa77fef16c598a305c8193401e2464d17c6"
