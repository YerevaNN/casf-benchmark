"""Check all selected graph contracts and token-fragment parsing without generation."""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from core import Parser, atomic_json, read_manifest, topology
from orchestration import partition
from molgen3D.data_processing.coordtoken import CodeStream


def main():
    root = Path(sys.argv[1])
    config = json.loads((root / 'config.json').read_text())
    rows = read_manifest(root / 'inputs/primary_1k.csv', config['primary_hash'])
    panel = read_manifest(root / 'inputs/optimization_100.csv', config['panel_hash'])
    tokenizer = AutoTokenizer.from_pretrained(str(root / 'model'), local_files_only=True)
    parser = Parser(tokenizer)
    tested, negatives = 0, 0
    for row in rows + [{'topology_id': 'explicit-hydrogens', 'generator_prompt_smiles': '[H]C([H])([H])[H]'}]:
        top = topology(row)
        stream = CodeStream(top.tokens, top.positions, tuple(i % 4096 for i in range(len(top.positions))), 4095)
        text = '[CONFORMER]' + stream.serialize() + '[/CONFORMER]'
        ids = tokenizer.encode(text, add_special_tokens=False)
        if parser.reference(ids, top) != parser.direct(ids, top) or parser.direct(ids, top) != ('ok', stream):
            raise ValueError('Valid stream parser mismatch: ' + row['topology_id'])
        tested += 1
        for malformed in [text.replace('<4095>', ''), text.replace('[/CONFORMER]', ''), text.replace('<4095>', '<4096>')]:
            bad_ids = tokenizer.encode(malformed, add_special_tokens=False)
            if parser.reference(bad_ids, top) != parser.direct(bad_ids, top):
                raise ValueError('Failure classification differs')
            if parser.direct(bad_ids, top)[0] == 'ok':
                raise ValueError('Malformed stream accepted')
            negatives += 1
        if '@' in text:
            opposite = text.replace('@@', '@', 1) if '@@' in text else text.replace('@', '@@', 1)
            bad_ids = tokenizer.encode(opposite, add_special_tokens=False)
            if parser.direct(bad_ids, top)[0] != 'graph_mismatch':
                raise ValueError('Stereochemistry mismatch accepted')
            negatives += 1
    result = {'passed': True, 'selected_ligands': len(rows), 'valid_parser_cases': tested, 'invalid_or_stereo_cases': negatives, 'new_qwen_attempts': 0}
    world_size = config['world_size']
    result['world_size'] = world_size
    result['primary_ligands_per_gpu'] = [len(partition(rows, rank, world_size)) for rank in range(world_size)]
    result['screen_ligands_per_gpu'] = [len(partition(panel, rank, world_size)) for rank in range(world_size)]
    atomic_json(root.parent / 'cpu_validation.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
