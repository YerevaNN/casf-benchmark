import importlib.util
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).parents[2] / "scripts/b200_final_generation"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("v22_replay", SCRIPTS / "v22_replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
sys.path.remove(str(SCRIPTS))


def test_replay_allows_only_output_relocation(tmp_path):
    snapshot = {"seed_base": 20261127, "optimization_root": "/original", "active_sequences": 2048}
    candidate = {**snapshot, "optimization_root": str(tmp_path)}
    replay.check_config(snapshot, candidate, tmp_path)
    candidate["active_sequences"] = 1024
    with pytest.raises(ValueError, match="active_sequences"):
        replay.check_config(snapshot, candidate, tmp_path)
