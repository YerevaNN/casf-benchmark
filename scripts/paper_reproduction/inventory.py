#!/usr/bin/env python3
"""Locate current paper coordinate inputs; hash files without changing source data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import csv
import yaml

ROOT = Path(__file__).resolve().parents[2]
WEKA = Path('/mnt/weka/mbedrosian')
RESEARCH = WEKA / 'code/casf-benchmark'
QWEN = WEKA / 'pharma_generation_analysis'


def inspect(record):
    path = Path(record['source'])
    if not path.is_file():
        return {**record, 'exists': False, 'bytes': None, 'sha256': None}
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return {**record, 'exists': True, 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def records(baseline_root=None):
    paper = ROOT / 'paper/current'
    labels = json.loads((paper/'plinder22-data/provenance.json').read_text())['methods']
    catalog = yaml.safe_load((ROOT/'src/casf_benchmark/config/generation_runs.yaml').read_text())['runs']
    qwen_roots = {
        'qwen_1p7b_v2_coordtoken_step41054': 'v2_1p7b_coordtoken_step41054',
        'qwen_0p6b_v2_fsq_step41054': 'v2_fsq_step41054_corrected',
        'qwen_0p6b_v2_binned_pm12_step66057': 'v2_binned_pm12_step66057',
        'qwen_1p7b_v2_binned_pm12_step66057': 'v2_1p7b_binned_pm12_step66057',
    }
    for entry in catalog:
        label = entry['label']
        if label not in labels and label not in qwen_roots:
            continue
        path = Path(entry['cohorts']['druglike']) / 'generation_results.pickle'
        if label in qwen_roots:
            path = QWEN/qwen_roots[label]/'gen_results'/f'{label}_plinder/generation_results.pickle'
        elif label.startswith('torsion_independent'):
            path = RESEARCH/'data/results/generation/plinder_independent_torsion'/label/'generation_results.pickle'
        yield dict(panel='plinder', method=label, role='generation', molecule='', source=str(path),
                   relative_path=f'plinder/generation/{label}/generation_results.pickle')
    label = 'rdkit_random_minimized_22_druglike'
    path = Path('/mnt/weka/vtarasov/outputs/casf_benchmark_runs/druglike_baselines/gen_results')/label/'generation_results.pickle'
    yield dict(panel='plinder',method=label,role='generation',molecule='',source=str(path),
               relative_path=f'plinder/generation/{label}/generation_results.pickle')
    for path in sorted((WEKA/'data/plinder/cleaned/split_by_molecule_dedup_0.05_anchor_triplet').glob('*.sdf')):
        yield dict(panel='plinder',method='',role='reference',molecule=path.stem,source=str(path),
                   relative_path=f'plinder/references/{path.name}')
    families = yaml.safe_load((ROOT/'src/casf_benchmark/config/casf_generation_families.yaml').read_text())['families']
    for panel, csv_path in [('core', 'figure-data/candidates/core-entries.csv'),
                             ('ref', 'results-data/ref-panel/per-entry.csv')]:
        with (paper/csv_path).open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            method, mol = row['method'], row['mol_id']
            if method == 'chembl3d_gt_pb':
                root = QWEN/'reference_datasets'/panel
            else:
                family = next(x for x in families if method in [x['method_prefix']+'_'+t for t in ('fixed','chembl_count')])
                root = Path(family[f'{panel}_root'])
            path = (baseline_root/panel/f'{mol}.pickle') if method=='chembl3d_gt_pb' and baseline_root else root/'generation'/method/f'{mol}.sdf'
            yield dict(panel=panel,method=method,role='evaluated_pool',molecule=mol,source=str(path),
                       relative_path=f'casf/{panel}/{method}/{path.name}')
            indices = path.with_suffix('.indices.tsv')
            if indices.exists():
                yield dict(panel=panel,method=method,role='attempt_indices',molecule=mol,source=str(indices),
                           relative_path=f'casf/{panel}/{method}/{indices.name}')
        for mol in sorted({x['mol_id'] for x in rows}):
            path = WEKA/'data/casf16'/('CASF16/core_chembl3d_exact_intersection_ligands' if panel=='core' else 'CASF16_REF/ligands')/f'{mol}.mol2'
            yield dict(panel=panel,method='casf_crystal',role='reference',molecule=mol,source=str(path),
                       relative_path=f'casf/{panel}/references/{mol}.mol2')


    # The appendix compares four current Qwen checkpoints on CASF ref.
    runs=json.loads((paper/'results-data/qwen-size-representation/sources.json').read_text())['runs']
    with (paper/'results-data/qwen-size-representation/casf-per-entry.csv').open() as f:
        comparison=list(csv.DictReader(f))
    for row in comparison:
        label=runs[row['model']][0]
        if label=='qwen_1p7b_v2_coordtoken_step41054':continue  # Already in the main comparison.
        method=label+'_fixed';mol=row['mol_id']
        family=next(x for x in families if x['method_prefix']==label)
        path=Path(family['ref_root'])/'generation'/method/f'{mol}.sdf'
        yield dict(panel='ref',method=method,role='evaluated_pool',molecule=mol,source=str(path),
                   relative_path=f'casf/ref/{method}/{path.name}')
        indices=path.with_suffix('.indices.tsv')
        if indices.exists():
            yield dict(panel='ref',method=method,role='attempt_indices',molecule=mol,source=str(indices),
                       relative_path=f'casf/ref/{method}/{indices.name}')

    # These small records identify the extra inputs used by current paper checks.
    for filename in ('dashboard-inputs.json','pharmacophore-inputs.json'):
        for row in json.loads((ROOT/'paper/reproduction'/filename).read_text()):
            yield {k:v for k,v in row.items() if k not in ('exists','bytes','sha256')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--baseline-root',type=Path,help='Output from export_baseline.py')
    args=p.parse_args()
    if args.output.exists(): p.error('Output exists; choose a new path.')
    items=list(records(args.baseline_root))
    print('Hashing',len(items),'inputs',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        result=list(pool.map(inspect,items))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    from collections import Counter
    print(Counter((r['panel'],r['role'],r['exists']) for r in result))
    print('Bytes:',sum(r['bytes'] or 0 for r in result))

if __name__=='__main__':main()
