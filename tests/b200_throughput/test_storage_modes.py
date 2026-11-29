from types import SimpleNamespace

import numpy as np

from core import load_tokens, save_tokens, store_ligand


def test_uncompressed_storage_preserves_all_attempt_arrays_and_invalid_slots(tmp_path):
    top = SimpleNamespace(row={'topology_id': 'ligand', 'generator_prompt_smiles': 'C'}, positions=[0])
    ids = [[151672, 3], [], [7]]
    xyz = np.asarray([[[1, 2, 3]], [[np.nan] * 3], [[-1, 0, 1]]], dtype=np.float32)
    for compressed in [True, False]:
        directory = tmp_path / str(compressed)
        save_tokens(directory / 'tokens.npz', ids, compressed=compressed)
        assert load_tokens(directory / 'tokens.npz') == ids
        receipt = store_ligand(directory, top, ids, ['ok', 'parse_error', 'ok'], xyz, {},
                               123, compressed=compressed)
        assert receipt['successes'] == 2 and receipt['compressed'] == compressed
    with np.load(tmp_path / 'True/ligand.npz') as compressed, np.load(tmp_path / 'False/ligand.npz') as stored:
        assert set(compressed.files) == set(stored.files)
        for key in compressed.files:
            assert compressed[key].dtype == stored[key].dtype
            assert compressed[key].tobytes() == stored[key].tobytes()
