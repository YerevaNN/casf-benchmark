import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('graph', [False, True])
def test_memory_preflight_exercises_largest_atom_count_at_every_actual_width(monkeypatch, graph):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(Decoder=object))
    def stream(tokens, positions, codes, register):
        return SimpleNamespace(graph_tokens=tokens, atom_positions=positions,
                               atom_codes=codes, molecular_code=register)
    monkeypatch.setitem(sys.modules, 'molgen3D.data_processing.coordtoken', SimpleNamespace(CodeStream=stream))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/optimized_decoder.py'
    spec = importlib.util.spec_from_file_location('memory_preflight_decoder', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    decoder = module.OptimizedDecoder.__new__(module.OptimizedDecoder)
    tops = [SimpleNamespace(tokens=('x',)*width, positions=tuple(range(atoms)))
            for width, atoms in [(9,2),(10,3),(17,1)]]
    calls = []
    decoder.decode = lambda top, parsed, chunk, graph: calls.append((top, parsed, chunk, graph))
    result = decoder.memory_preflight(tops, 256, graph)
    assert [c[0] for c in calls] == [tops[1], tops[2]]
    assert result['shapes'] == 2 and result['synthetic_decodes'] == 512
    assert result['new_qwen_attempts'] == 0
    assert result['cuda_graph'] is graph
    for top, parsed, chunk, used_graph in calls:
        assert chunk == 256 and used_graph is graph and len(parsed) == 256
        assert all(status == 'ok' and s.graph_tokens == top.tokens
                   and s.atom_positions == top.positions and s.atom_codes == (0,) * len(top.positions)
                   and s.molecular_code == 0 for status, s in parsed)
