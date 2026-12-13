#!/usr/bin/env python3
"""Recalculate CASF recovery and clustering from the saved post-PB SDF pools."""
import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import pickle
from pathlib import Path
import time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from casf_benchmark.cli.analyze_conformer_sets import load_ligand_mol_strict
from casf_benchmark.analysis.common_protocol import common_energy
from casf_benchmark.analysis.metrics import best_aligned_rmsd, greedy_cluster_metrics

ROOT=Path(__file__).resolve().parents[2]


def task(item):
    pool,reference,expected=item
    RDLogger.DisableLog('rdApp.*')
    start=time.monotonic()
    path=Path(pool['source'])
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=pool['sha256']:raise ValueError(f'Changed file {path}')
    with Path(reference['source']).open('rb') as f:ref_digest=hashlib.file_digest(f,'sha256').hexdigest()
    if ref_digest!=reference['sha256']:raise ValueError('Changed reference')
    if path.suffix=='.pickle':
        with path.open('rb') as f:mols=pickle.load(f)
    else:
        mols=list(Chem.SDMolSupplier(str(path),removeHs=False)) if path.stat().st_size else []
    if any(m is None for m in mols):raise ValueError(f'Unreadable molecule {path}')
    ref=load_ligand_mol_strict(Path(reference['source']))
    if expected.pop('_energy_only',False):
        energies=[common_energy(m)['energy'] for m in mols]
        finite=np.array([e for e in energies if e is not None],dtype=float)
        values={'n_energy':len(finite), 'mean_energy':finite.mean() if len(finite) else np.nan,
                'std_energy':finite.std() if len(finite) else np.nan,
                'min_energy':finite.min() if len(finite) else np.nan,
                'max_energy':finite.max() if len(finite) else np.nan,
                'median_energy':np.median(finite) if len(finite) else np.nan}
    else:
        distances=np.array([best_aligned_rmsd(m,ref) for m in mols])
        if not np.isfinite(distances).all():raise ValueError('Invalid RMSD')
        values={'post_pb_confs':len(mols),'casf_best_rmsd':distances.min() if len(mols) else np.nan,
                'casf_hit_0p5':float((distances<=.5).any()),'casf_hit_0p75':float((distances<=.75).any()),
                **({} if expected.pop('_matching_only',False) else greedy_cluster_metrics(mols,thresholds=(.5,1.0)))}
    checks=[]
    for key,value in values.items():
        if key not in expected:continue
        old=expected[key];tolerance=1e-5 if key=='casf_best_rmsd' else (1e-6 if key.endswith('_energy') else 1e-10)
        checks.append(dict(panel=pool['panel'],method=pool['method'],molecule=pool['molecule'],metric=key,
            expected=old,actual=value,tolerance=tolerance,match=bool(np.isclose(old,value,rtol=0,atol=tolerance,equal_nan=True))))
    return checks,time.monotonic()-start


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--molecules-per-panel',type=int,default=2)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--energy-only',action='store_true',help='Check common-H MMFF94s energies on ChEMBL-count pools')
    p.add_argument('--qwen-comparison-only',action='store_true',help='Check the four-model appendix matching comparison')
    p.add_argument('--baseline-only',action='store_true',help='Check exported ChEMBL3D baseline pools')
    args=p.parse_args()
    if args.baseline_only and (args.qwen_comparison_only or args.energy_only):p.error('Choose one check type.')
    if args.energy_only and args.qwen_comparison_only:p.error('Choose one check type.')
    if args.output.exists():p.error('Output exists.')
    args.output.mkdir(parents=True)
    inventory=json.loads(gzip.decompress(args.manifest.read_bytes()) if args.manifest.suffix == '.gz' else args.manifest.read_bytes())
    if args.data_root:
        for r in inventory:r['source']=str(args.data_root/r['relative_path'])
    inputs={(r['panel'],r['method'],r['molecule']):r for r in inventory if r['exists'] and r['role'] in ('reference','evaluated_pool')}
    tasks=[];selected={}
    for panel,csv in [('core','figure-data/candidates/core-entries.csv'),('ref','results-data/ref-panel/per-entry.csv')]:
        if args.qwen_comparison_only and panel!='ref':continue
        frame=pd.read_csv(ROOT/'paper/current'/csv)
        if args.qwen_comparison_only:
            descriptors=frame.loc[frame.method.eq('chembl3d_gt_pb'),['mol_id','heavy_atoms','rotatable_bonds']].drop_duplicates('mol_id')
            qdir=ROOT/'paper/current/results-data/qwen-size-representation'
            runs=json.loads((qdir/'sources.json').read_text())['runs']
            frame=pd.read_csv(qdir/'casf-per-entry.csv').rename(columns={'pb_pass_confs':'post_pb_confs'})
            frame['method']=frame.model.map(lambda key:runs[key][0]+'_fixed')
            frame=frame.merge(descriptors,on='mol_id',validate='many_to_one')
            frame['_matching_only']=True
        molecules=frame[['mol_id','heavy_atoms','rotatable_bonds']].drop_duplicates().sort_values(['rotatable_bonds','heavy_atoms','mol_id'])
        # Deterministic spread over flexibility; omit the largest tail for a bounded smoke test.
        indices=np.linspace(0,len(molecules)*.65,args.molecules_per_panel,dtype=int)
        ids=molecules.iloc[indices].mol_id.tolist();selected[panel]=ids
        if args.energy_only:
            energy_file='energy-data/per_molecule.csv' if panel=='core' else 'results-data/core-ref-protocol/ref/per_molecule.csv'
            energy=pd.concat([pd.read_csv(ROOT/'paper/current'/energy_file),pd.read_csv(ROOT/f'paper/current/results-data/qwen-v2/{panel}/energy-per-molecule.csv')]).drop_duplicates(['method','mol_id'],keep='last').set_index(['method','mol_id'])
        selected_mask=frame.method.eq('chembl3d_gt_pb') if args.baseline_only else frame.method.str.endswith(('_fixed','_chembl_count'))
        for row in frame[frame.mol_id.isin(ids) & selected_mask].to_dict('records'):
            if args.energy_only:
                if not row['method'].endswith('_chembl_count'):continue
                row.update(energy.loc[(row['method'],row['mol_id'])].to_dict())
                row['_energy_only']=True
            key=(panel,row['method'],row['mol_id'])
            tasks.append((inputs[key],inputs[panel,'casf_crystal',row['mol_id']],row))
    all_checks=[];times=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures={executor.submit(task,t):t[0] for t in tasks}
        for f in as_completed(futures):
            checks,seconds=f.result();all_checks.extend(checks);times.append(seconds)
            r=futures[f];print(r['panel'],r['method'],r['molecule'],round(seconds,1),flush=True)
            pd.DataFrame(all_checks).to_csv(args.output/'comparison.csv',index=False)
    report=dict(energy_only=args.energy_only,selected_molecules=selected,pools=len(tasks),checks=len(all_checks),
                mismatches=sum(not r['match'] for r in all_checks),total_cpu_task_seconds=sum(times))
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return bool(report['mismatches'])

if __name__=='__main__':raise SystemExit(main())
