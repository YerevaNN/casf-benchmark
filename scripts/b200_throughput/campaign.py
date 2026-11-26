"""Execute the approved finite sequence and stop on the first failed gate."""
import json
from pathlib import Path
import subprocess
import sys
import time

from core import atomic_json


def main():
    config_path = Path(sys.argv[1])
    config = json.loads(config_path.read_text())
    root = Path(config['root'])
    phases = ['smoke_hf', 'smoke_vllm', 'hf_full', 'screens', 'candidate_full']
    began = time.time()
    for phase in phases:
        atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': phase, 'started_at': began, 'updated_at': time.time()})
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('run.py')), '--config', str(config_path), '--phase', phase])
        if result.returncode:
            atomic_json(root / 'STATUS.json', {'state': 'failed', 'phase': phase, 'returncode': result.returncode, 'updated_at': time.time(), 'note': 'Stopped; no automatic retry or additional generation.'})
            raise SystemExit(result.returncode)
    hf = json.loads((root / 'results/hf_full-timing.json').read_text())
    candidate = json.loads((root / 'results/candidate_full-timing.json').read_text())
    selected = json.loads((root / 'results/selection.json').read_text())
    report = {'hf': hf, 'candidate': candidate, 'selection': selected, 'budget': json.loads((root / 'generation_budget.json').read_text()), 'steady_wall_speedup': hf['wall_seconds'] / candidate['wall_seconds'], 'cold_wall_speedup': hf['cold_wall_seconds'] / candidate['cold_wall_seconds'], 'successful_throughput_ratio': candidate['successful_conformers_per_second'] / hf['successful_conformers_per_second'], 'limitations': ['One full run per implementation; tiny differences are not statistically established.', '100-ligand neutral screen; rare charged inputs checked by baseline replay.', 'Mode B skipped: separate vLLM worker has no verified shared-stream integration.', 'Intervals enclosing generation include host work; no claim of exclusive Qwen kernel time.']}
    atomic_json(root / 'REPORT.json', report)
    lines = ['B200 paper-pair throughput pilot', '', 'Implementation | Attempts | Successes | Complete steady seconds | Cold seconds | Successes/second', '--- | ---: | ---: | ---: | ---: | ---:']
    for label, row in [('Basic Hugging Face', hf), ('Selected candidate', candidate)]:
        lines.append(f"{label} | {row['attempts']} | {row['successes']} | {row['wall_seconds']:.2f} | {row['cold_wall_seconds']:.2f} | {row['successful_conformers_per_second']:.3f}")
    lines += ['', f"Steady wall speedup: {report['steady_wall_speedup']:.3f}x", f"Cold wall speedup: {report['cold_wall_speedup']:.3f}x", f"New sampled generations: {sum(report['budget']['counts'].values()):,}", '', *report['limitations']]
    (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')
    atomic_json(root / 'STATUS.json', {'state': 'complete', 'updated_at': time.time(), 'report': str(root / 'REPORT.json')})


if __name__ == '__main__':
    main()
