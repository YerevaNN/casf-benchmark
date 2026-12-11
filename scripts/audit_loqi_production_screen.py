"""Audit every saved attempt; compare full-cohort geometry and valid-only diversity."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from casf_benchmark.pilot.qc import QC_EXTREME_DISTANCE, flag_conformer, reference_geometry
from casf_benchmark.pilot.schema import AttemptStatus, plan_attempts
from casf_benchmark.pilot.storage import read_binary_shard


SPEC=importlib.util.spec_from_file_location('precision_audit',Path(__file__).with_name('audit_loqi_precision_full100.py'))
precision=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(precision)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_case(task):
    path, rows, attempts = task
    path=Path(path)
    summary=json.loads((path/'summary.json').read_text())
    if summary['status']!='complete':
        raise ValueError('Incomplete candidate cannot be qualified')
    output=[]
    ranges=[]
    for rep in summary['passes']:
        repetition=rep['repetition']
        lower,upper=rep.get('attempt_index_start',0),rep.get('attempt_index_stop',attempts)
        if not 0 <= lower < upper <= attempts:
            raise ValueError('Invalid attempt-index window')
        ranges.append((lower,upper))
        pass_attempts=upper-lower
        canonical=path/f'rep-{repetition:02d}'/'coalesced'/'cohort'
        shard_paths=[p.parent for p in canonical.rglob('shard.json')]
        if not shard_paths:
            raise ValueError('Missing sealed canonical output')
        shards=[read_binary_shard(path) for path in sorted(shard_paths)]
        indexes=summary['case']['target_indexes']
        if any(m['config']!=summary['config'] or m['method']!='loqi' for m,_,_ in shards):
            raise ValueError('Stored generator config or method mismatch')
        expected=[s for i in sorted(indexes) for s in plan_attempts([rows[i]],method='loqi',n_attempts=attempts,ordinal_offset=i)
                  if lower <= s.attempt_index < upper]
        observed=sorted(item for _,records,_ in shards for item in zip(records['target_ordinal'],records['attempt_index'],records['seed']))
        if observed!=[(s.target_ordinal,s.attempt_index,s.seed) for s in expected]:
            raise ValueError('Duplicate, missing, misordered or wrongly seeded attempt')
        target_shards={}
        for shard in shards:
            for target in shard[0]['targets']:
                if target['target_ordinal'] in target_shards:
                    raise ValueError('A ligand occurs in multiple canonical shards')
                target_shards[target['target_ordinal']]=(target,shard)
        per_target={}
        for i in indexes:
            row=rows[i]
            declared,(_,records,coords)=target_shards[i]
            if (declared['topology_id']!=row['topology_id'] or
                declared['heavy_atom_count']!=int(row['heavy_atom_count']) or
                declared['total_atom_count']!=int(row['total_atom_count']) or declared['method_attempts']!=pass_attempts):
                raise ValueError('Stored topology identity/count mismatch')
            heavy,bonds,angles=reference_geometry(row['generator_prompt_smiles'])
            selected=records[records['target_ordinal']==i]
            flags=Counter()
            pools={'strict_qc':[],'core_geometry':[]}
            arrays=[]
            successes=0
            for record in selected:
                if int(record['status'])!=int(AttemptStatus.SUCCESS):
                    continue
                successes+=1
                start,count=int(record['coord_offset']),int(record['coord_atoms'])
                array=coords[start:start+count]
                if count!=int(row['total_atom_count']) or array.shape!=(count,3) or not np.isfinite(array).all():
                    raise ValueError('Successful attempt has missing/nonfinite/wrong-sized coordinates')
                arrays.append(array)
                code=flag_conformer(array,heavy_atom_count=heavy,bonds=bonds,angles=angles)
                flags.update(name for name,bit in precision.FLAGS.items() if code&bit)
                if code==0:
                    pools['strict_qc'].append(array[:heavy])
                if code & ~QC_EXTREME_DISTANCE == 0:
                    pools['core_geometry'].append(array[:heavy])
            per_target[i]=dict(topology_id=row['topology_id'], attempts=pass_attempts,successes=successes,
                flags={name:flags[name] for name in precision.FLAGS},
                pools={key:np.asarray(value).reshape(-1,heavy,3) for key,value in pools.items()})
            alternative=path/f'rep-{repetition:02d}'/'per_ligand'/f'target-{i:04d}'
            if alternative.is_dir():
                other,other_records,other_coords=read_binary_shard(alternative)
                expected_coords=np.concatenate(arrays) if arrays else np.empty((0,3),dtype=np.float32)
                if other['config']!=summary['config'] or not np.array_equal(other_coords,expected_coords):
                    raise ValueError('Storage policies changed coordinates or generation config')
                for field in ('target_ordinal','attempt_index','seed','status','detail','coord_atoms'):
                    if not np.array_equal(selected[field],other_records[field]):
                        raise ValueError('Storage policies changed attempt identities/status')
        output.append(dict(repetition=repetition,targets=per_target))
    if summary['case'].get('distinct_attempt_chunks'):
        ordered=sorted(ranges)
        if ordered[0][0]!=0 or ordered[-1][1]!=attempts or any(a[1]!=b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Distinct passes duplicate or omit attempt indexes')
    return path.name,summary,output


def compare_target(task):
    index,base,candidate=task
    metrics={key:dict(reference=base[key],candidate=candidate[key]) for key in ('attempts','successes','flags')}
    metrics.update(target_index=index,topology_id=base['topology_id'],
        valid_counts={mask:dict(reference=len(base['pools'][mask]),candidate=len(candidate['pools'][mask])) for mask in base['pools']},
        comparisons={mask:precision.pool_comparison(base['pools'][mask],candidate['pools'][mask]) for mask in base['pools']})
    return metrics


def combine_workers(workers):
    """Combine disjoint ligand partitions and measure their actual pass makespan."""
    first=workers[0][0]
    if any(summary['config']!=first['config'] for summary,_ in workers):
        raise ValueError('Four-GPU qualification workers have different generation configs')
    combined_passes=[]
    timings=[]
    for repetition in range(len(first['passes'])):
        targets={}
        selected=[]
        for summary,passes in workers:
            values=passes[repetition]
            if values['repetition']!=repetition or targets.keys() & values['targets'].keys():
                raise ValueError('Duplicate ligand or wrong pass in four-GPU qualification')
            targets.update(values['targets'])
            selected.append(summary['passes'][repetition])
        combined_passes.append(dict(repetition=repetition,targets=targets))
        makespan=max(p['finished_epoch'] for p in selected)-min(p['started_epoch'] for p in selected)
        timings.append(dict(repetition=repetition,generation_seconds=max(p['generation_seconds'] for p in selected),
            started_epoch=min(p['started_epoch'] for p in selected),
            finished_epoch=max(p['finished_epoch'] for p in selected),
            pipeline_wall_seconds=makespan,
            storage=dict(coalesced=dict(write_and_checksum_readback_seconds=max(
                p['storage']['coalesced']['write_and_checksum_readback_seconds'] for p in selected),
                sealed_shards=sum(p['storage']['coalesced']['sealed_shards'] for p in selected),
                bytes=sum(p['storage']['coalesced']['bytes'] for p in selected)))))
    summary=dict(first,passes=timings,allocated_gpus=len(workers),
        total_seconds=max(s['total_seconds'] for s,_ in workers))
    return summary,combined_passes


def merge_attempt_chunks(summary, passes):
    """Compare the complete distinct-attempt ensemble, not replayed timings."""
    if not summary['case'].get('distinct_attempt_chunks'):
        raise ValueError('Only verified distinct attempt chunks can be merged')
    indexes=set(passes[0]['targets'])
    if any(set(p['targets'])!=indexes for p in passes):
        raise ValueError('Distinct chunks have different ligand coverage')
    targets={}
    for index in sorted(indexes):
        chunks=[p['targets'][index] for p in passes]
        if len({chunk['topology_id'] for chunk in chunks})!=1:
            raise ValueError('Chunk topology identities differ')
        targets[index]=dict(topology_id=chunks[0]['topology_id'],
            attempts=sum(c['attempts'] for c in chunks),successes=sum(c['successes'] for c in chunks),
            flags={key:sum(c['flags'][key] for c in chunks) for key in chunks[0]['flags']},
            pools={mask:np.concatenate([c['pools'][mask] for c in chunks]) for mask in chunks[0]['pools']})
    timings=summary['passes']
    start=min(p['started_epoch'] for p in timings)
    end=max(p['finished_epoch'] for p in timings)
    combined=dict(repetition=0,started_epoch=start,finished_epoch=end,pipeline_wall_seconds=end-start,
        generation_seconds=sum(p['generation_seconds'] for p in timings),
        storage=dict(coalesced={key:sum(p['storage']['coalesced'][key] for p in timings)
            for key in ('write_and_checksum_readback_seconds','sealed_shards','bytes')}))
    return dict(summary,passes=[combined]),[dict(repetition=0,targets=targets)]


def diversity_noninferiority_supported(diversity,contract):
    allow_reference_unassessable=contract.get('allow_reference_unassessable_diversity',False)
    return bool(diversity) and all(
        (d['candidate_assessability_losses']==0 if allow_reference_unassessable else d['unassessable_ligands']==0)
        and bool(d['cluster_relative_change']) and all(
            v['lower_95']>=contract['minimum_cluster_ratio']-1 for v in d['cluster_relative_change'].values())
        for d in diversity.values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--workload',type=Path,required=True)
    p.add_argument('--reference-root',type=Path)
    p.add_argument('--reference-workload',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--groups-only',action='store_true',help='Report combined qualification groups, not duplicate worker comparisons')
    p.add_argument('--merge-distinct-passes',action='store_true',help='Audit all unique attempt chunks as one complete ensemble')
    a=p.parse_args()
    if a.output.exists():
        raise ValueError(f'Refusing to overwrite {a.output}')
    plan=json.loads((a.experiment_root/'plan.json').read_text())
    if digest(a.workload)!=plan['workload_sha256']:
        raise ValueError('Frozen workload checksum mismatch')
    rows=list(csv.DictReader(a.workload.open()))
    reference_rows=list(csv.DictReader((a.reference_workload or a.workload).open()))
    cases=[a.run_root/c['case_id'] for c in plan['cases']]
    reference=a.reference_root or a.run_root/'fp32-reference'
    if reference not in cases:
        cases.append(reference)
    with mp.get_context('spawn').Pool(a.workers) as pool:
        loaded={name:(summary,values) for name,summary,values in pool.map(inspect_case,
            [(str(c),reference_rows if c==reference else rows,plan['attempts_per_ligand']) for c in cases])}
        for name,members in plan.get('qualification_groups',{}).items():
            loaded[name]=combine_workers([loaded[member] for member in members])
            if a.merge_distinct_passes:
                loaded[name]=merge_attempt_chunks(*loaded[name])
        base_summary,base_passes=loaded[reference.name]
        base={t['topology_id']:t for t in base_passes[0]['targets'].values()}
        reports={}
        details={}
        for name,(summary,passes) in loaded.items():
            if a.groups_only and name not in plan.get('qualification_groups',{}):
                continue
            expected_workload=digest(a.reference_workload or a.workload) if name==reference.name else plan['workload_sha256']
            if summary['workload_sha256']!=expected_workload:
                raise ValueError('Candidate workload provenance mismatch')
            reports[name]=[]
            details[name]=[]
            for rep in passes:
                values=pool.map(compare_target,[(i,base[t['topology_id']],t) for i,t in sorted(rep['targets'].items())
                    if t['topology_id'] in base])
                if not values:
                    raise ValueError('Engineering panel has no frozen quality-reference ligands')
                details[name].append(dict(repetition=rep['repetition'],ligands=values))
                intervals={'generation_success':precision.bootstrap_difference(
                    [v['successes']['reference']/v['attempts']['reference'] for v in values],
                    [v['successes']['candidate']/v['attempts']['candidate'] for v in values])}
                diversity={}
                for mask in ('core_geometry','strict_qc'):
                    intervals[mask]=precision.bootstrap_difference(
                        [v['valid_counts'][mask]['reference']/v['attempts']['reference'] for v in values],
                        [v['valid_counts'][mask]['candidate']/v['attempts']['candidate'] for v in values])
                    valid=[v['comparisons'][mask] for v in values if v['comparisons'][mask]['assessable']]
                    cluster_ratios={threshold:precision.bootstrap_difference(np.ones(len(valid)),
                        [v['clusters'][threshold]['candidate']/v['clusters'][threshold]['reference'] for v in valid])
                        for threshold in ('0.5','1.0','1.5','2.0')} if valid else {}
                    for interval in cluster_ratios.values():
                        interval['unit']='candidate/reference cluster ratio minus one'
                    diversity[mask]=dict(assessable_ligands=len(valid),unassessable_ligands=len(values)-len(valid),
                        reference_unassessable_ligands=sum(v['valid_counts'][mask]['reference']<2 for v in values),
                        candidate_assessability_losses=sum(v['valid_counts'][mask]['reference']>=2 and
                            v['valid_counts'][mask]['candidate']<2 for v in values),
                        cluster_relative_change=cluster_ratios,
                        coverage_mean={threshold:{direction:float(np.mean([v['ensemble_coverage'][threshold][direction] for v in valid])) if valid else None
                            for direction in ('reference_by_candidate','candidate_by_reference')} for threshold in ('0.5','1.0','1.5','2.0')})
                geometry_ok=all(v['lower_95']>=-plan['quality_contract']['noninferiority_margin_absolute'] for v in intervals.values())
                diversity_ok=diversity_noninferiority_supported(diversity,plan['quality_contract'])
                timing=summary['passes'][rep['repetition']]
                attempts=sum(t['attempts'] for t in rep['targets'].values())
                coalesced_seconds=timing['storage']['coalesced']['write_and_checksum_readback_seconds']
                reports[name].append(dict(repetition=rep['repetition'],ligands=len(values),attempts=attempts,
                    generated_ligands=len(rep['targets']),quality_sample_attempts=sum(v['attempts']['candidate'] for v in values),
                    geometry_noninferiority_supported=geometry_ok,valid_only_cluster_noninferiority_supported=diversity_ok,
                    quality_screen_passed=geometry_ok and diversity_ok and len(values)==plan['quality_contract']['full_cohort_ligands'],
                    paired_ligand_intervals=intervals,
                    totals=dict(successes=sum(v['successes']['candidate'] for v in values),
                        core_geometry=sum(v['valid_counts']['core_geometry']['candidate'] for v in values),
                        strict_qc=sum(v['valid_counts']['strict_qc']['candidate'] for v in values)),
                    all_generated_ligands_totals=dict(successes=sum(t['successes'] for t in rep['targets'].values()),
                        core_geometry=sum(len(t['pools']['core_geometry']) for t in rep['targets'].values()),
                        strict_qc=sum(len(t['pools']['strict_qc']) for t in rep['targets'].values())),
                    generation_seconds=timing['generation_seconds'],coalesced_write_and_readback_seconds=coalesced_seconds,
                    attempts_per_generation_second=attempts/timing['generation_seconds'] if timing['generation_seconds'] else None,
                    attempts_per_generation_storage_second=(attempts/timing.get('pipeline_wall_seconds',timing['generation_seconds']+coalesced_seconds)
                        if timing['generation_seconds'] else None),
                    diversity=diversity,storage=timing['storage']))
                print(f'audited {name} repetition {rep["repetition"]}: geometry={geometry_ok} diversity={diversity_ok}',flush=True)
    a.output.mkdir(parents=True)
    payload=dict(status='audit_complete',plan_sha256=digest(a.experiment_root/'plan.json'),
        quality_contract=plan['quality_contract'],reference=str(reference),summary=reports,
        raw_rmsd_rejection_gate=False,coordinates_modified=False,automatic_production_promotion=False,
        limitations=['Broad geometry and ensemble screens, not experimental accuracy, energy or dedicated stereochemical validation',
                     'Same-size packing changes the joint deterministic RNG stream; compare distributions rather than bitwise identity',
                     'Timing repetitions reuse seeds and are not independent stochastic replicates'])
    for filename,value in (('QUALITY_REPORT.json',payload),('PER_LIGAND.json',details)):
        (a.output/filename).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
