#!/usr/bin/env python3
"""Rebuild current displays in a disposable copy; never overwrite frozen inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [
    'results-data/three-dataset-tables/build_tables.py',
    'results-data/build_druglike_table.py',
    'results-data/diversity-combined/render.py',
    'results-data/core-ref-protocol/build_figures.py',
    'results-data/core-ref-protocol/build_energy_table.py',
    'results-data/size-flexibility/build_figure.py',
    'results-data/conformer-landscapes/build_figure.py',
    'results-data/cdpkit-pharmacophore-mixture/render.py',
    'results-data/qwen-size-representation/build_figures.py',
    'plinder22-data/molecule-tracking/plot.py',
    'appendix-data/build.py',
    'results-data/torsional-diversity/render.py',
    'results-data/generation-production/render.py',
    'plinder22-data/plot_datasets.py',
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True, help='New, nonexistent directory')
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists():
        p.error('Output already exists; choose a new directory to preserve previous results.')
    frozen = ROOT / 'paper/current'
    work = out / 'paper'
    shutil.copytree(frozen, work)
    logs = out / 'logs'
    logs.mkdir()
    figures = sorted(x.relative_to(frozen) for x in (frozen / 'figures').rglob('*.pdf'))
    # Rebuilt figures must actually be generated, not just copied from the snapshot.
    for path in (work / 'figures').rglob('*'):
        if path.is_file():
            path.unlink()
    before = {str(x.relative_to(work)): (x.read_bytes(), x.stat().st_mtime_ns) for x in (work / 'tables').glob('*.tex')}
    report = {'commands': [], 'figures': [], 'tables': []}
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'MPLCONFIGDIR': str(out / 'mpl-cache')}
    for script in SCRIPTS:
        with (logs / (script.replace('/', '__') + '.log')).open('w') as log:
            run = subprocess.run([sys.executable, str(work / script)], cwd=work, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        report['commands'].append({'script': script, 'exit_code': run.returncode})
        print(script, run.returncode, flush=True)
    # This plot writes beside its data, unlike the other renderers.
    for ext in ('pdf', 'png', 'svg'):
        path = work / f'plinder22-data/molecule-tracking/plinder22-molecule-tracking.{ext}'
        # Only copy if its renderer actually succeeded.
        if report['commands'][9]['exit_code'] == 0 and path.exists():
            shutil.copy2(path, work / f'figures/figure-plinder-molecule-tracking.{ext}')
    for relative in figures:
        path = work / relative
        record = {'path': str(relative), 'rebuilt': path.exists()}
        png = relative.with_suffix('.png')
        if path.exists() and (frozen / png).exists() and (work / png).exists():
            from PIL import Image
            import numpy as np
            old, new = [np.asarray(Image.open(p).convert('RGB')).astype(float)
                        for p in (frozen / png, work / png)]
            record['same_image_shape'] = old.shape == new.shape
            if old.shape == new.shape:
                record['mean_pixel_difference_0_to_255'] = float(abs(old-new).mean())
        report['figures'].append(record)
    for relative, (old, mtime) in before.items():
        new = (work / relative).read_bytes()
        # Text equality also catches changes to sorting, highlighting and captions.
        report['tables'].append({'path': relative, 'identical': new == old,
                                 'rebuilt': (work / relative).stat().st_mtime_ns != mtime,
                                 'sha256': hashlib.sha256(new).hexdigest()})
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Rebuilt figures:', sum(x['rebuilt'] for x in report['figures']), '/', len(figures))
    print('Report:', out / 'report.json')
    return int(any(x['exit_code'] for x in report['commands']) or
               any(not x['rebuilt'] for x in report['figures']))


if __name__ == '__main__':
    sys.exit(main())
