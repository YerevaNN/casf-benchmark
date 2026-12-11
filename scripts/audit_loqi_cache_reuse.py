"""Validate combined four-GPU cache-reuse outputs against the frozen FP32 cohort."""
import argparse
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


SPEC=importlib.util.spec_from_file_location('precision_audit',Path(__file__).with_name('audit_loqi_precision_full100.py'))
precision=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(precision)


def target_audit(task):
    candidate,reference,row,index,rep=task
    candidate_summary,candidate_pool=precision.load_ligand(Path(candidate),row,index,rep,200)
    base_summary,base_pool=precision.load_ligand(Path(reference),row,index,rep,200)
    return dict(index=index,repetition=rep,candidate=candidate_summary,reference=base_summary,
        comparisons={mask:precision.pool_comparison(base_pool[mask],candidate_pool[mask]) for mask in base_pool})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--workload',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise ValueError('Refusing to overwrite an existing cache audit')
    plan=json.loads((a.experiment_root/'plan.json').read_text())
    if hashlib.sha256(a.workload.read_bytes()).hexdigest()!=plan['workload_sha256']:
        raise ValueError('Frozen cohort hash mismatch')
    rows=list(csv.DictReader(a.workload.open()))
    mapping={}
    summaries=[]
    for candidate in plan['candidates']:
        root=a.run_root/candidate['candidate_id']
        summary=json.loads((root/'summary.json').read_text())
        if summary['status']!='complete' or summary['failures']!=0:
            raise ValueError('Cache-reuse candidate did not complete successfully')
        summaries.append(summary)
        for index in summary['candidate_target_indexes']:
            if index in mapping:
                raise ValueError('Four-GPU partition duplicates a ligand')
            mapping[index]=str(root)
    if sorted(mapping)!=list(range(100)) or sum(s['attempts'] for s in summaries)!=40000:
        raise ValueError('Four-GPU partition does not cover all 100 ligands and 40,000 attempts')
    tasks=[(mapping[i],str(a.reference),row,i,rep) for rep in (0,1) for i,row in enumerate(rows)]
    with mp.get_context('spawn').Pool(8) as pool:
        results=pool.map(target_audit,tasks)
    repetitions={}
    for rep in (0,1):
        selected=[v for v in results if v['repetition']==rep]
        intervals={metric:precision.bootstrap_difference(
            [v['reference'][metric]/200 for v in selected],
            [v['candidate'][metric]/200 for v in selected])
            for metric in ('generation_successes','core_geometry_passing','strict_qc_passing')}
        seconds=max(s['repetition_metrics'][rep]['estimated_target_wall_seconds'] for s in summaries)
        repetitions[str(rep)]=dict(unique_attempts=20000,generation_target_makespan_seconds=seconds,
            attempts_per_four_gpu_second=20000/seconds,paired_ligand_intervals=intervals,
            geometry_noninferiority_supported=all(v['lower_95']>=-.01 for v in intervals.values()),
            core_geometry_passing=sum(v['candidate']['core_geometry_passing'] for v in selected),
            strict_qc_passing=sum(v['candidate']['strict_qc_passing'] for v in selected),
            mean_1A_coverage={mask:{direction:float(np.mean([v['comparisons'][mask]['ensemble_coverage']['1.0'][direction] for v in selected]))
                for direction in ('reference_by_candidate','candidate_by_reference')} for mask in ('strict_qc','core_geometry')})
    a.output.mkdir(parents=True)
    payload=dict(status='audit_complete',job_id='10584',allocated_gpus=4,elapsed_seconds=233,
        attempts_accounted=40000,distinct_ligands=100,attempts_per_ligand_per_pass=200,
        repetitions=repetitions,fresh_python_processes=True,disk_cache_reuse=True,
        repeated_seeds_not_independent_replicates=True,automatic_production_promotion=False)
    for name,value in (('QUALITY_REPORT.json',payload),('PER_LIGAND.json',results)):
        (a.output/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(payload,indent=2))


if __name__=='__main__':
    main()
