#!/usr/bin/env python3
"""Recompute PLINDER metrics from saved coordinates, without reading RMSD caches."""
import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from rdkit import RDLogger
from casf_benchmark.analysis.plinder_panel import load_reference_sdf_dir, headline_coverage, heavy_atom_conformers, score_conformer_pool
from casf_benchmark.analysis.druglike_covmat import compute_rmsd_matrices
from casf_benchmark.analysis.metrics import greedy_cluster_metrics

ROOT = Path(__file__).resolve().parents[2]


def calculate(task):
    label, smiles, reference, generated, pb = task
    RDLogger.DisableLog('rdApp.*')
    start = time.monotonic()
    mols = heavy_atom_conformers(generated)
    matrices, missing, invalid = compute_rmsd_matrices({smiles: reference}, {smiles: mols}, 1)
    if missing or invalid or not np.isfinite(matrices[smiles]).all():
        raise ValueError(f'Invalid RMSD matrix: {label} {smiles}')
    if pb:
        row = score_conformer_pool((smiles, mols, reference['names'][0]))
    else:
        row = {'n_generated': len(mols), **greedy_cluster_metrics(mols, thresholds=(0.5, 1.0))}
    row.update(headline_coverage(matrices[smiles], inclusive=True))
    return {**row, 'label':label, 'smiles':smiles, 'name':reference['names'][0],
            'seconds':time.monotonic()-start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--data-root',type=Path,help='Use bundle-relative paths instead of original source paths')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--names', nargs='*', default=['Acetazolamide','Fosmidomycin'],
                   help='Molecule names; use --all-molecules for the full panel')
    p.add_argument('--all-molecules', action='store_true')
    p.add_argument('--labels', nargs='*')
    p.add_argument('--posebusters', action='store_true',help='Also recalculate PB and energy (slower)')
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.output.exists():p.error('Output exists; choose a new directory.')
    args.output.mkdir(parents=True)
    inventory=json.loads(gzip.decompress(args.manifest.read_bytes()) if args.manifest.suffix == '.gz' else args.manifest.read_bytes())
    expected=pd.read_csv(ROOT/'paper/current/plinder22-data/per-molecule.csv')
    labels=set(args.labels or expected.label.unique())
    extra=pd.read_csv(ROOT/'paper/current/results-data/qwen-size-representation/plinder-per-molecule.csv')
    expected=pd.concat([expected,extra]).drop_duplicates(['label','smiles'],keep='first')
    if not labels.issubset(set(expected.label)):p.error('Unknown model label.')
    def path(r):return args.data_root/r['relative_path'] if args.data_root else Path(r['source'])
    refs=[r for r in inventory if r['panel']=='plinder' and r['role']=='reference']
    ground=load_reference_sdf_dir(path(refs[0]).parent)
    if not args.all_molecules:
        ground={s:r for s,r in ground.items() if r['names'][0] in args.names}
        if len(ground)!=len(args.names):p.error('Some requested names are absent.')
    pools=[r for r in inventory if r['panel']=='plinder' and r['role']=='generation' and r['method'] in labels]
    if {r['method'] for r in pools}!=labels:raise ValueError('Manifest is missing requested methods')
    used=pools+refs
    for r in used:
        with path(r).open('rb') as stream:
            h=hashlib.file_digest(stream,'sha256').hexdigest()
        if h!=r['sha256']:raise ValueError(f'Input hash changed: {path(r)}')
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[]
        for r in pools:
            # Trusted local research pickles only. Public consumers should use an SDF export.
            with path(r).open('rb') as f:generated=pickle.load(f)
            for s,ref in ground.items():
                futures.append(executor.submit(calculate,(r['method'],s,ref,generated[s],args.posebusters)))
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            print(row['label'],row['name'],round(row['seconds'],1),flush=True)
            pd.DataFrame(rows).to_csv(args.output/'recalculated.csv',index=False)
    actual=pd.DataFrame(rows)
    compared=[]
    for row in actual.to_dict('records'):
        old=expected[(expected.label==row['label']) & (expected.smiles==row['smiles'])].iloc[0]
        for key,value in row.items():
            if key not in old or key in ('label','smiles','name'):continue
            if isinstance(value,(float,int)) and pd.notna(old[key]):
                # Float32 RMSD matrices are the original cache convention.
                tolerance=1e-6 if key.startswith('mat_') else 1e-10
                compared.append(dict(label=row['label'],name=row['name'],metric=key,
                    expected=float(old[key]),actual=float(value),delta=float(value-old[key]),
                    tolerance=tolerance,match=bool(np.isclose(value,old[key],rtol=0,atol=tolerance))))
    pd.DataFrame(compared).to_csv(args.output/'comparison.csv',index=False)
    report=dict(molecules=len(ground),methods=len(pools),rows=len(rows),checks=len(compared),
                mismatches=sum(not r['match'] for r in compared),posebusters=args.posebusters,
                environment={x:importlib.metadata.version(x) for x in ('rdkit','numpy','pandas','posebusters')},
                input_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return int(report['mismatches']>0)

if __name__=='__main__':sys.exit(main())
