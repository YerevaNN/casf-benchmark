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
    'results-data/production-validation/build.py',
    'results-data/library-design/archive_inputs.py',
    'results-data/three-dataset-tables/build_tables.py',
    'results-data/library-design/tables.py',
    'results-data/library-design/figure7.py',
    'results-data/diversity-combined/render.py',
    'results-data/plinder-energy/render.py',
    'results-data/plinder-sampling/render.py',
    'results-data/core-ref-protocol/build_energy_table.py',
    'results-data/size-flexibility/build_figure.py',
    'results-data/conformer-landscapes/build_figure.py',
    'results-data/cdpkit-pharmacophore-mixture/render.py',
    'results-data/qwen-size-representation/build_figures.py',
    'appendix-data/build.py',
    'results-data/torsional-diversity/render.py',
]


def pixels(pdf):
    import pymupdf
    with pymupdf.open(pdf) as document:
        return [page.get_pixmap(dpi=144).digest for page in document]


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
    manifest = json.loads((ROOT / 'paper/source-manifest.json').read_text())
    figures = [Path(name) for name in manifest['figure_files']]
    # Rebuilt figures must actually be generated, not just copied from the snapshot.
    for path in (work / 'figures').rglob('*'):
        if path.suffix in {'.pdf', '.svg', '.png'}:
            path.unlink()
    before = {name: ((work / name).read_bytes(), (work / name).stat().st_mtime_ns)
              for name in manifest['tex_files'] if name.startswith('tables/')}
    report = {'commands': [], 'figures': [], 'tables': []}
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'MPLCONFIGDIR': str(out / 'mpl-cache')}
    for script in SCRIPTS:
        with (logs / (script.replace('/', '__') + '.log')).open('w') as log:
            run = subprocess.run([sys.executable, str(work / script)], cwd=work, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        report['commands'].append({'script': script, 'exit_code': run.returncode})
        print(script, run.returncode, flush=True)
    for relative in figures:
        path = work / relative
        record = {'path': str(relative), 'rebuilt': path.exists()}
        if path.exists():
            record['same_pdf_pixels'] = pixels(path) == pixels(frozen / relative)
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
               any(not x.get('same_pdf_pixels') for x in report['figures']) or
               any(not x['identical'] for x in report['tables']))


if __name__ == '__main__':
    sys.exit(main())
