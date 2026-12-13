#!/usr/bin/env python3
"""Export only the paper's ChEMBL3D pools, validating saved energy identities."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import pickle
import pandas as pd
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('reference_protocol',ROOT/'docs/ref_protocol_analysis/calculate.py')
protocol=importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


def export(task):
    job,destination=task
    RDLogger.DisableLog('rdApp.*')
    mols=protocol.reference_mols(job)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as f:pickle.dump(mols,f,protocol=4)
    return dict(panel=job['panel'],molecule=job['mol_id'],conformers=len(mols),path=str(destination))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('/mnt/weka/mbedrosian'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.output.exists():p.error('Output exists.')
    args.output.mkdir(parents=True)
    jobs=[]
    for panel,csv in [('core','figure-data/candidates/core-entries.csv'),('ref','results-data/ref-panel/per-entry.csv')]:
        rows=pd.read_csv(ROOT/'paper/current'/csv)
        rows=rows[rows.method.eq('chembl3d_gt_pb')]
        mapping=pd.read_csv(args.data_root/f'data/casf16/casf16_{panel}_chembl3d_exact_intersection.csv',dtype=str).fillna('').set_index('ligand_id').to_dict('index')
        energies=pd.read_csv(args.data_root/f'pharma_generation_analysis/reference_datasets/{panel}/analysis/tables/geometric_energy_values.csv')
        energies={(method,mol):g.sort_values('conformer_index').energy.tolist() for (method,mol),g in energies.groupby(['method','mol_id'])}
        for row in rows.to_dict('records'):
            mol=row['mol_id']
            jobs.append(dict(panel=panel,mol_id=mol,mapping=mapping[mol],n_retained=int(row['post_pb_confs']),
                             all_energies=energies['chembl3d_gt',mol],pb_energies=energies['chembl3d_gt_pb',mol]))
    (args.output/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
    # The original loader uses this module-level root. It is inherited by Linux workers.
    protocol.DEFAULT_CHEMBL_DATASET_ROOT=args.data_root/'data/chembl3d'
    results=[];failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(export,(job,args.output/job['panel']/(job['mol_id']+'.pickle'))):job for job in jobs}
        for future in as_completed(futures):
            job=futures[future]
            try:results.append(future.result())
            except Exception as e:failures.append(dict(panel=job['panel'],molecule=job['mol_id'],error=str(e)))
            if (len(results)+len(failures))%50==0:print(len(results),'exported',len(failures),'failed',flush=True)
    (args.output/'report.json').write_text(json.dumps(dict(exported=results,failures=failures),indent=2)+'\n')
    print(len(results),'exported;',len(failures),'failed')
    return bool(failures)

if __name__=='__main__':raise SystemExit(main())
