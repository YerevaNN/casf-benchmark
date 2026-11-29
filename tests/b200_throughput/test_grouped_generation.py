import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def model_module(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/models.py'
    spec = importlib.util.spec_from_file_location('grouped_models', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grouped_generation_preserves_ligand_attempt_seeds_and_output_order(monkeypatch):
    from core import attempt_seed
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    engine.config = {'seed_base': 123, 'temperature': 1., 'top_p': 1., 'top_k': 50,
        'suppress_tokens': [151929], 'max_new_tokens': 1000, 'max_model_len': 2048}
    engine.tokenizer = SimpleNamespace(encode=lambda text, **kw: [len(text)])
    engine.params = lambda **kw: SimpleNamespace(**kw)
    observed = {}

    def generate(requests, params, use_tqdm):
        observed.update(requests=requests, params=params)
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[i], stop_reason=151672)])
                for i in range(len(requests))]

    engine.model = SimpleNamespace(generate=generate, llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False))
    tops = [SimpleNamespace(row={'topology_id': name, 'generator_prompt_smiles': smiles})
            for name, smiles in [('first', 'C'), ('second', 'CC')]]
    result = engine.generate_many(tops, 3, 2)
    assert result == [[[0, 151672], [1, 151672]], [[2, 151672], [3, 151672]]]
    assert [p.seed for p in observed['params']] == [attempt_seed(123, name, i)
        for name in ['first', 'second'] for i in [3, 4]]
    assert all(p._bad_words_token_ids == [[151929]] and p.max_tokens == 1000 for p in observed['params'])
    assert observed['requests'][0] == observed['requests'][1]
    assert observed['requests'][1] != observed['requests'][2]
    assert engine.generate(tops[0], 3, 2) == result[0]


def test_grouped_generation_rejects_context_truncation_before_model_call(monkeypatch):
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    engine.config = {'max_new_tokens': 1000, 'max_model_len': 1024}
    engine.tokenizer = SimpleNamespace(encode=lambda *a, **kw: list(range(25)))
    top = SimpleNamespace(row={'generator_prompt_smiles': 'C'})
    with pytest.raises(ValueError, match='context limit'):
        engine.generate_many([top], 0, 1000)
