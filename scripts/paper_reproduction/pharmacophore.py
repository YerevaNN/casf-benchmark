#!/usr/bin/env python3
"""Replay a native CDPKit screen and the paper's primary pharmacophore aggregation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import warnings
import numpy as np
import pandas as pd
import yaml
from casf_benchmark.analysis.plinder22_cdpkit import create_screening_database, screen_queries
from casf_benchmark.cli import cdpkit_plinder22_exploration as engine
from casf_benchmark.analysis.plinder22_ligandscout import METHODS

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Output exists.')
    args.output.mkdir(parents=True)
    source=args.archive/'data/results/cdpkit_plinder22_exploration_v1'
    prepared=args.archive/'data/results/ligandscout_plinder22_v1'
    panel=pd.read_csv(prepared/'panel.csv')
    sid=panel.loc[panel.name.eq('Acetazolamide'),'smiles_id'].item()
    queries=[json.loads(line) for line in (source/'queries'/f'{sid}.jsonl').read_text().splitlines()]
    selected=[];seen=set()
    for i,q in enumerate(queries):
        key=(q['family'],q['condition'])
        if q['radius_angstrom']==.5 and key not in seen:
            selected.append(i);seen.add(key)
    inputs=[]
    def record(path):
        with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        inputs.append({'path':str(path.relative_to(args.archive)),'sha256':h})
    sdf=[prepared/'libraries'/method/f'{sid}.sdf' for method in METHODS]
    for path in sdf:record(path)
    db_report=create_screening_database(sdf,args.output/'native-smoke.psd')
    hits=screen_queries(args.output/'native-smoke.psd',[queries[i] for i in selected])
    with np.load(source/'screening'/f'{sid}.npz',allow_pickle=False) as f:
        expected=f['hits'][selected]
    native_report={'molecule':'Acetazolamide','queries':len(selected),'candidates':hits.shape[1],
                   'membership_checks':int(hits.size),'mismatches':int((hits!=expected).sum()),
                   'database':db_report}
    print('Native screening:',native_report['mismatches'],'mismatches',flush=True)
    # Keep the original aggregation code, with an explicit primary-query slice.
    sliced=args.output/'primary-inputs';(sliced/'queries').mkdir(parents=True);(sliced/'screening').mkdir()
    (sliced/'references').mkdir()
    shutil.copy2(source/'references/shared_folds.json',sliced/'references/shared_folds.json')
    count=0
    for sid in panel.smiles_id:
        qpath=source/'queries'/f'{sid}.jsonl';mpath=source/'screening'/f'{sid}.npz'
        record(qpath);record(mpath)
        qs=[json.loads(line) for line in qpath.read_text().splitlines()]
        indices=[i for i,q in enumerate(qs) if q['family']=='shared_ligand' and q['condition']=='6/6'
                 and q['radius_angstrom']==.5 and q['construction_count']==2 and q['support_rule']=='all']
        count+=len(indices)
        (sliced/'queries'/f'{sid}.jsonl').write_text(''.join(json.dumps(qs[i])+'\n' for i in indices))
        with np.load(mpath,allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        for k in ('hits','query_ids','native_pose_hits'):arrays[k]=arrays[k][indices]
        np.savez_compressed(sliced/'screening'/f'{sid}.npz',**arrays)
    config=yaml.safe_load((ROOT/'src/casf_benchmark/config/pharmacophore_exploration_plinder22.yaml').read_text())
    config['output_dir']=str(sliced);config['prepared_input_root']=str(prepared);config['sampling']['budgets']=[1000]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Mean of empty slice.')
        warnings.filterwarnings('ignore',message='invalid value encountered in scalar divide')
        query_rows,validity=engine._coverage_rows(config)
    parent,molecule=engine._hierarchical_coverage(query_rows)
    actual=molecule.groupby('recipe').coverage.mean()
    frozen=pd.read_csv(ROOT/'paper/current/results-data/cdpkit-pharmacophore-mixture/coverage-primary.csv')
    expected=frozen[(frozen.family=='shared_ligand') & (frozen.condition=='6/6') &
                    (frozen.radius_angstrom==.5) & (frozen.budget==1000)].set_index('recipe').coverage
    comparison=pd.concat([actual.rename('actual'),expected.rename('expected')],axis=1)
    comparison['match']=np.isclose(comparison.actual,comparison.expected,rtol=0,atol=1e-12)
    comparison.to_csv(args.output/'coverage-comparison.csv')
    molecule.to_csv(args.output/'per-molecule.csv',index=False)
    report={'native_screening':native_report,'primary_queries':count,'coverage_rows':len(comparison),
            'coverage_mismatches':int((~comparison.match).sum()),'input_files':inputs,
            'scope':'Fresh candidate feature extraction and native matching for one molecule; primary aggregation from archived screens for all molecules. Query construction and full screening were not rerun.'}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(comparison.to_string())
    return bool(report['coverage_mismatches'] or native_report['mismatches'])

if __name__=='__main__':raise SystemExit(main())
