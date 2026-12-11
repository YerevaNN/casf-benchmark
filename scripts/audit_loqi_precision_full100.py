#!/usr/bin/env python3
"""Paired full-cohort LoQI audit; raw RMSD is diagnostic, not a quality gate."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from rdkit import rdBase

from casf_benchmark.pilot.qc import (
    QC_NON_FINITE, QC_ATOM_COUNT, QC_EXTREME_DISTANCE, QC_STERIC_CLASH,
    QC_BOND_LENGTH, QC_BOND_ANGLE, QC_DISCONNECTED_GEOMETRY,
    flag_conformer, reference_geometry,
)
from casf_benchmark.pilot.schema import AttemptStatus, plan_attempts
from casf_benchmark.pilot.storage import read_binary_shard

FLAGS = dict(non_finite=QC_NON_FINITE, atom_count=QC_ATOM_COUNT,
    extreme_distance=QC_EXTREME_DISTANCE, steric_clash=QC_STERIC_CLASH,
    bond_length=QC_BOND_LENGTH, bond_angle=QC_BOND_ANGLE,
    disconnected_geometry=QC_DISCONNECTED_GEOMETRY)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rmsd_matrix(left, right):
    """All fixed-atom-order, no-reflection Kabsch distances, in angstrom."""
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:] or a.shape[-1] != 3:
        raise ValueError("Expected two nonempty ensembles sharing (atoms,3)")
    if not len(a) or not len(b) or not a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("RMSD requires nonempty finite coordinates")
    a, b = a-a.mean(axis=1, keepdims=True), b-b.mean(axis=1, keepdims=True)
    cov = np.einsum('ani,bnj->abij', a, b)
    singular = np.linalg.svd(cov, compute_uv=False)
    sign = np.where(np.linalg.det(cov) < 0, -1.0, 1.0)
    trace = singular[...,0] + singular[...,1] + sign*singular[...,2]
    square = (np.sum(a*a, axis=(1,2))[:,None] + np.sum(b*b, axis=(1,2))[None,:] - 2*trace)/a.shape[1]
    return np.sqrt(np.maximum(square, 0))


def distance_summary(matrix):
    values = matrix[np.triu_indices(len(matrix), k=1)]
    if not len(values):
        return dict(pairs=0, mean=None, median=None, p95=None)
    return dict(pairs=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)))


def clusters(matrix, threshold):
    centers = []
    for index in range(len(matrix)):
        if all(matrix[index, center] > threshold for center in centers):
            centers.append(index)
    return len(centers)


def bootstrap_difference(left, right, *, seed=20261130, samples=10000):
    """Resample ligands, not the correlated conformers within each ligand."""
    delta = np.asarray(right, dtype=float)-np.asarray(left, dtype=float)
    if not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Paired bootstrap requires finite ligand-level values")
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, len(delta), size=(samples, len(delta)))].mean(axis=1)
    return dict(mean_difference=float(delta.mean()), lower_95=float(np.quantile(means,.025)),
                upper_95=float(np.quantile(means,.975)), unit="fraction, candidate minus reference")


def pool_comparison(base, candidate, *, limit=80):
    # Equal pool sizes prevent differing QC yields from masquerading as diversity.
    n = min(limit, len(base), len(candidate))
    if n < 2:
        return dict(equal_pool_size=n, assessable=False)
    a = base[np.linspace(0, len(base)-1, n, dtype=int)]
    b = candidate[np.linspace(0, len(candidate)-1, n, dtype=int)]
    aa, bb, ab = rmsd_matrix(a,a), rmsd_matrix(b,b), rmsd_matrix(a,b)
    return dict(equal_pool_size=n, assessable=True,
        reference_pairwise=distance_summary(aa), candidate_pairwise=distance_summary(bb),
        clusters={str(t):dict(reference=clusters(aa,t), candidate=clusters(bb,t)) for t in (.5,1.,1.5,2.)},
        nearest_candidate_to_reference=dict(mean=float(ab.min(axis=0).mean()),median=float(np.median(ab.min(axis=0)))),
        nearest_reference_to_candidate=dict(mean=float(ab.min(axis=1).mean()),median=float(np.median(ab.min(axis=1)))),
        ensemble_coverage={str(t):dict(reference_by_candidate=float(np.mean(ab.min(axis=1)<=t)),
                                      candidate_by_reference=float(np.mean(ab.min(axis=0)<=t))) for t in (.5,1.,1.5,2.)})


def load_ligand(root, row, target, repetition, attempts):
    paths = list(root.glob(f'workers/*/shards/target_{target:04d}_rep_{repetition:02d}'))
    if len(paths) != 1:
        raise ValueError(f"Need exactly one sealed shard for {root.name}/{target}/{repetition}: {paths}")
    metadata, records, coordinates = read_binary_shard(paths[0])
    if metadata['method'] != 'loqi' or len(records) != attempts:
        raise ValueError("Wrong method or terminal attempt count")
    targets = metadata['targets']
    if len(targets) != 1 or targets[0]['topology_id'] != row['topology_id']:
        raise ValueError("Ligand identity mismatch")
    if any(int(targets[0][key]) != int(row[key]) for key in ('heavy_atom_count','total_atom_count')):
        raise ValueError("Stored topology descriptors differ from frozen ligand")
    if int(targets[0]['method_attempts']) != attempts:
        raise ValueError("Stored topology attempt budget mismatch")
    if not np.array_equal(records['target_ordinal'],np.full(attempts,target)) or not np.array_equal(records['attempt_index'],np.arange(attempts)):
        raise ValueError("Duplicate, missing or wrong-ordinal attempt")
    expected = plan_attempts([row],method='loqi',n_attempts=attempts,ordinal_offset=target)
    if not np.array_equal(records['seed'],[s.seed for s in expected]):
        raise ValueError("Seed identity mismatch")
    heavy,bonds,angles = reference_geometry(row['generator_prompt_smiles'])
    if heavy != int(row['heavy_atom_count']):
        raise ValueError("Heavy-atom topology order/count mismatch")
    raw, valid, core_pool, flags, successes, core = [], [], [], Counter(), 0, 0
    for record in records:
        if int(record['status']) != int(AttemptStatus.SUCCESS):
            continue
        successes += 1
        start, count = int(record['coord_offset']),int(record['coord_atoms'])
        if count != int(row['total_atom_count']):
            raise ValueError("Stored coordinate atom count differs from supplied topology")
        array = coordinates[start:start+count]
        if array.shape != (count,3) or not np.isfinite(array).all():
            raise ValueError("Successful record has missing/nonfinite coordinate data")
        code = flag_conformer(array,heavy_atom_count=heavy,bonds=bonds,angles=angles)
        flags.update(name for name,bit in FLAGS.items() if code&bit)
        raw.append(array[:heavy])
        core += int((code & ~QC_EXTREME_DISTANCE)==0)
        if (code & ~QC_EXTREME_DISTANCE)==0:
            core_pool.append(array[:heavy])
        if code == 0:
            valid.append(array[:heavy])
    raw = np.asarray(raw,dtype=float) if raw else np.empty((0,heavy,3))
    valid = np.asarray(valid,dtype=float) if valid else np.empty((0,heavy,3))
    core_pool = np.asarray(core_pool,dtype=float) if core_pool else np.empty((0,heavy,3))
    summary = dict(attempts=attempts, generation_successes=successes, core_geometry_passing=core,
        strict_qc_passing=len(valid), qc_flags={name:flags[name] for name in FLAGS},
        raw_all_pairs_rmsd=distance_summary(rmsd_matrix(raw,raw)) if len(raw)>1 else None)
    return summary, dict(strict_qc=valid, core_geometry=core_pool)


def audit_target(task):
    run, names, row, target, repetition, attempts = task
    loaded = {name:load_ligand(Path(run)/name,row,target,repetition,attempts) for name in names}
    return dict(target_index=target, topology_id=row['topology_id'], repetition=repetition,
        heavy_atom_count=int(row['heavy_atom_count']), total_atom_count=int(row['total_atom_count']),
        rotatable_bond_count=int(row['rotatable_bond_count']),
        methods={name:loaded[name][0] for name in names},
        comparisons={f'{reference}__{name}':pool_comparison(loaded[reference][1]['strict_qc'],loaded[name][1]['strict_qc'])
            for reference in ('fp32-matched','fp32-factored') if reference in loaded
            for name in names if name != reference},
        core_geometry_comparisons={f'{reference}__{name}':pool_comparison(loaded[reference][1]['core_geometry'],loaded[name][1]['core_geometry'])
            for reference in ('fp32-matched','fp32-factored') if reference in loaded
            for name in names if name != reference})


def aggregate(results, names, repetitions, plan, run):
    out = {}
    margin = plan['quality_contract']['noninferiority_margin_absolute']
    for repetition in range(repetitions):
        subset = [r for r in results if r['repetition']==repetition]
        methods = {}
        for name in names:
            rows = [r['methods'][name] for r in subset]
            totals = {key:sum(r[key] for r in rows) for key in (
                'attempts','generation_successes','core_geometry_passing','strict_qc_passing')}
            totals['qc_flags'] = {key:sum(r['qc_flags'][key] for r in rows) for key in FLAGS}
            timing = json.loads((run/name/'summary.json').read_text())
            seconds = timing['repetition_metrics'][repetition]['estimated_target_wall_seconds']
            totals.update(target_seconds=seconds, generation_successes_per_gpu_second=totals['generation_successes']/seconds,
                          strict_qc_passing_per_gpu_second=totals['strict_qc_passing']/seconds,
                          total_candidate_wall_seconds=timing['wall_seconds'])
            methods[name] = totals
        paired = {}
        for reference in ('fp32-matched','fp32-factored'):
            if reference not in names:
                continue
            for name in names:
                if name == reference:
                    continue
                intervals = {}
                for metric in ('generation_successes','core_geometry_passing','strict_qc_passing'):
                    intervals[metric] = bootstrap_difference(
                        [r['methods'][reference][metric]/r['methods'][reference]['attempts'] for r in subset],
                        [r['methods'][name][metric]/r['methods'][name]['attempts'] for r in subset],
                        samples=plan['quality_contract']['ligand_bootstrap_samples'])
                state = ('noninferiority_supported' if all(v['lower_95'] >= -margin for v in intervals.values())
                         else 'regression_supported' if any(v['upper_95'] < -margin for v in intervals.values())
                         else 'indeterminate')
                key = f'{reference}__{name}'
                pools = [r['comparisons'][key] for r in subset if r['comparisons'][key]['assessable']]
                core_pools = [r['core_geometry_comparisons'][key] for r in subset if r['core_geometry_comparisons'][key]['assessable']]
                worst = sorted(subset,key=lambda r:r['methods'][name]['strict_qc_passing']-r['methods'][reference]['strict_qc_passing'])[:10]
                paired[key] = dict(geometry_conclusion=state, paired_ligand_bootstrap=intervals,
                    valid_only_diversity_ligands=len(pools),
                    core_geometry_diversity_ligands=len(core_pools),
                    core_geometry_cluster_means={str(t):{who:float(np.mean([p['clusters'][str(t)][who] for p in core_pools])) if core_pools else None
                                            for who in ('reference','candidate')} for t in (.5,1.,1.5,2.)},
                    cluster_means={str(t):{who:float(np.mean([p['clusters'][str(t)][who] for p in pools])) if pools else None
                                            for who in ('reference','candidate')} for t in (.5,1.,1.5,2.)},
                    valid_only_ensemble_matching={direction:{stat:float(np.mean([p[direction][stat] for p in pools])) if pools else None
                        for stat in ('mean','median')} for direction in ('nearest_candidate_to_reference','nearest_reference_to_candidate')},
                    worst_strict_qc_ligands=[dict(topology_id=r['topology_id'],reference=r['methods'][reference]['strict_qc_passing'],
                        candidate=r['methods'][name]['strict_qc_passing']) for r in worst],
                    raw_rmsd_used_as_rejection_gate=False,
                    interpretation="Geometry noninferiority is not proof of ensemble equivalence; inspect valid-only coverage and per-ligand tails")
        out[str(repetition)] = dict(methods=methods,comparisons=paired)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--workload',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.output_dir.exists():
        raise ValueError(f"Refusing to overwrite {args.output_dir}")
    plan=json.loads((args.experiment_root/'plan.json').read_text())
    if digest(args.workload) != plan['workload_sha256']:
        raise ValueError('Frozen cohort hash mismatch')
    with args.workload.open() as handle:
        rows=list(csv.DictReader(handle))
    if len(rows)!=100 or len({r['topology_id'] for r in rows})!=100:
        raise ValueError('Need all 100 distinct frozen ligands')
    names=[c['candidate_id'] for c in plan['candidates']]
    missing=[n for n in names if not (args.run_root/n/'summary.json').is_file()]
    if missing:
        raise ValueError(f'Incomplete candidates (no quality claim permitted): {missing}')
    repetitions,attempts=plan['repetitions'],plan['attempts_per_ligand']
    for name in names:
        if len(list((args.run_root/name).glob('workers/*/shards/*/shard.json'))) != len(rows)*repetitions:
            raise ValueError(f'Wrong shard coverage: {name}')
    tasks=[(str(args.run_root),names,row,target,rep,attempts)
           for rep in range(repetitions) for target,row in enumerate(rows)]
    with mp.get_context('spawn').Pool(args.workers) as pool:
        results=[]
        for result in pool.imap(audit_target,tasks,chunksize=1):
            results.append(result)
            if len(results)%10==0:
                print(f'audited_ligand_repetitions={len(results)}/{len(tasks)}',flush=True)
    payload=dict(status='audit_complete', input_ligands=len(rows), attempts_per_ligand=attempts,
        repetitions=repetitions, repeated_seeds_not_independent_replicates=True,
        generation_source_commit=plan['generation_source_commit'],
        plan_sha256=digest(args.experiment_root/'plan.json'),workload_sha256=digest(args.workload),
        analysis_source_sha256=digest(Path(__file__)),rdkit_version=rdBase.rdkitVersion,
        comparison='Within-ligand heavy-atom fixed-order Kabsch RMSD; no experimental structures',
        diversity_masks=dict(core_geometry='No severe geometry flags; permits extent above 25 A',
            strict_qc='Core geometry plus maximum heavy-atom distance <=25 A; an extent flag alone does not prove physical invalidity'),
        qc_selection_is_analysis_only=True,stored_coordinates_modified=False,
        automatic_production_promotion=False,
        limitations=['QC is a broad geometry screen, not energy or experimental validation',
                     'No symmetry-aware atom permutation or dedicated 3D stereochemistry validation',
                     'One fixed 100-ligand cohort; confidence intervals resample ligands, not repeated passes'],
        summary=aggregate(results,names,repetitions,plan,args.run_root))
    args.output_dir.mkdir(parents=True)
    for name,value in (('QUALITY_REPORT.json',payload),('PER_LIGAND.json',results)):
        (args.output_dir/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(payload,indent=2,sort_keys=True),flush=True)


if __name__=='__main__':
    main()
