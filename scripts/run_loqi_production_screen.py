"""Bounded LoQI 100-attempt production experiments, one resident model per case."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import yaml

from casf_benchmark.pilot.benchmark import _gpu_metadata, _source_provenance
from casf_benchmark.pilot.loqi import LoqiGenerator, effective_batch_size
from casf_benchmark.pilot.loqi_graph import collate_graphs, molecule_to_graph, prepare_molecule
from casf_benchmark.pilot.schema import AttemptStatus, plan_attempts
from casf_benchmark.pilot.storage import IncrementalShardWriter, read_binary_shard
from casf_benchmark.pilot.workload import load_workload


PROJECT = Path('/mnt/fs2/casf-chembl34')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


def project_path(path):
    path = Path(path).resolve()
    path.relative_to(PROJECT)
    return path


def pass_attempt_range(case, config, attempts, repetition):
    """Use distinct fixed-index chunks only when explicitly requested."""
    if not case.get('distinct_attempt_chunks', False):
        return 0, attempts
    chunk = int(config['benchmark_request_chunk_size'])
    repetitions = int(case['repetitions'])
    if chunk <= 0 or attempts != chunk * repetitions or not 0 <= repetition < repetitions:
        raise ValueError('Distinct attempt chunks must exactly cover the fixed attempt budget')
    return repetition * chunk, (repetition + 1) * chunk


def same_size_batches(specs, config, cap):
    by_atoms = defaultdict(list)
    for spec in specs:
        by_atoms[spec.total_atom_count].append(spec)
    batches = []
    for atoms, group in sorted(by_atoms.items()):
        size = min(cap, effective_batch_size(atoms, config['reference_batch_size'],
                   config['reference_size'], config['max_batch_size']))
        batches.extend(group[start:start+size] for start in range(0, len(group), size))
    return batches


def generate_packed(generator, specs, cap):
    """Pack only equal-atom-count graphs; never add dummy atoms or conformers."""
    templates = {}
    for spec in specs:
        if spec.topology_id in templates:
            continue
        molecule = prepare_molecule(spec.smiles, add_hs=generator.config['add_hs'])
        if molecule.error or molecule.molecule is None:
            raise ValueError(f'Invalid frozen ligand {spec.topology_id}: {molecule.error}')
        if molecule.molecule.GetNumAtoms() != spec.total_atom_count:
            raise ValueError('Frozen explicit-H atom count mismatch')
        templates[spec.topology_id] = molecule_to_graph(molecule.molecule,
            use_stereo_bonds=generator.config['use_stereo_bonds'])
    results = {}
    observed = []
    for batch_specs in same_size_batches(specs, generator.config, cap):
        graph = collate_graphs([templates[s.topology_id] for s in batch_specs])
        for result in generator._sample_batch(graph, batch_specs, record_timing=True):
            key = (result.spec.target_ordinal, result.spec.attempt_index)
            if key in results:
                raise ValueError('Duplicate packed attempt')
            results[key] = result
        observed.append(dict(atoms=batch_specs[0].total_atom_count, graphs=len(batch_specs),
                             topologies=len({s.topology_id for s in batch_specs})))
    ordered = [results[(s.target_ordinal, s.attempt_index)] for s in specs]
    return ordered, observed


def write_results(destination, results, rows, indexes, config, run_id):
    counts=Counter(r.spec.target_ordinal for r in results)
    targets = [dict(topology_id=rows[i]['topology_id'], target_ordinal=i,
        heavy_atom_count=int(rows[i]['heavy_atom_count']), total_atom_count=int(rows[i]['total_atom_count']),
        method_attempts=counts[i]) for i in indexes]
    writer = IncrementalShardWriter(destination, expected_attempts=len(results), run_id=run_id,
        method='loqi', shard_id=destination.name, targets=targets, config=config)
    try:
        writer.append(results)
        writer.finalize()
    except Exception:
        writer.close_incomplete()
        raise
    _, records, coordinates = read_binary_shard(destination)
    expected = [(r.spec.target_ordinal, r.spec.attempt_index, r.spec.seed) for r in results]
    actual = list(zip(records['target_ordinal'], records['attempt_index'], records['seed']))
    if actual != expected or not np.isfinite(coordinates).all():
        raise ValueError('Stored attempt identity or finite-coordinate verification failed')


def generate_with_bounded_writer(generator, specs, rows, indexes, destination, config, run_id,
                                 *, block_ligands, packing_cap=None, group_by_atoms=False):
    """Overlap GPU work with one ordered writer, retaining at most two blocks."""
    if group_by_atoms:
        return generate_with_grouped_shards(generator,specs,rows,indexes,destination,config,run_id,
            block_ligands=block_ligands,packing_cap=packing_cap)
    counts=Counter(s.target_ordinal for s in specs)
    targets=[dict(topology_id=rows[i]['topology_id'],target_ordinal=i,
        heavy_atom_count=int(rows[i]['heavy_atom_count']),total_atom_count=int(rows[i]['total_atom_count']),
        method_attempts=counts[i]) for i in indexes]
    writer=IncrementalShardWriter(destination,expected_attempts=len(specs),run_id=run_id,
        method='loqi',shard_id=destination.name,targets=targets,config=config)
    by_target=defaultdict(list)
    for spec in specs:
        by_target[spec.target_ordinal].append(spec)
    append_seconds=[]
    generation_seconds=0.
    batches=[]
    started=time.perf_counter()

    def append(results):
        tick=time.perf_counter()
        writer.append(results)
        append_seconds.append(time.perf_counter()-tick)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending=None
            for start in range(0,len(indexes),block_ligands):
                block=[s for i in indexes[start:start+block_ligands] for s in by_target[i]]
                tick=time.perf_counter()
                if packing_cap:
                    results,observed=generate_packed(generator,block,packing_cap)
                    batches.extend(observed)
                else:
                    results=generator.generate(block)
                generation_seconds+=time.perf_counter()-tick
                if [r.spec for r in results]!=block:
                    raise ValueError('Pipeline generation changed identities')
                # The previous block can be written during this block's GPU work.
                # Join before enqueuing another, so slow storage cannot grow RAM.
                if pending is not None:
                    pending.result()
                pending=pool.submit(append,results)
            if pending is not None:
                pending.result()
        tick=time.perf_counter()
        writer.finalize()
        _,records,coords=read_binary_shard(destination)
        expected=[(s.target_ordinal,s.attempt_index,s.seed) for s in specs]
        if list(zip(records['target_ordinal'],records['attempt_index'],records['seed']))!=expected or not np.isfinite(coords).all():
            raise ValueError('Pipeline stored identity/coordinate validation failed')
        write_seconds=sum(append_seconds)+time.perf_counter()-tick
    except Exception:
        writer.close_incomplete()
        raise
    return dict(generation_seconds=generation_seconds,pipeline_wall_seconds=time.perf_counter()-started,
        successes=int(np.count_nonzero(records['status']==int(AttemptStatus.SUCCESS))),
        storage=dict(coalesced=dict(write_and_checksum_readback_seconds=write_seconds,sealed_shards=1,
            bytes=sum(p.stat().st_size for p in destination.rglob('*') if p.is_file()))),batches=batches)


def generate_with_grouped_shards(generator,specs,rows,indexes,destination,config,run_id,
                                 *,block_ligands,packing_cap):
    """Keep equal-size ligands together while a bounded CPU writer seals blocks."""
    by_target=defaultdict(list)
    by_atoms=defaultdict(list)
    for spec in specs:
        by_target[spec.target_ordinal].append(spec)
    for i in indexes:
        by_atoms[int(rows[i]['total_atom_count'])].append(i)
    groups=[group[start:start+block_ligands] for _,group in sorted(by_atoms.items())
            for start in range(0,len(group),block_ligands)]
    generation_seconds=0.
    storage_seconds=[]
    successes=0
    batches=[]
    started=time.perf_counter()
    def write_block(path,results,block_indexes):
        tick=time.perf_counter()
        write_results(path,results,rows,block_indexes,config,run_id)
        storage_seconds.append(time.perf_counter()-tick)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=None
        for ordinal,block_indexes in enumerate(groups):
            block=[s for i in block_indexes for s in by_target[i]]
            tick=time.perf_counter()
            if packing_cap:
                results,observed=generate_packed(generator,block,packing_cap)
                batches.extend(observed)
            else:
                results=generator.generate(block)
            generation_seconds+=time.perf_counter()-tick
            if [r.spec for r in results]!=block:
                raise ValueError('Grouped pipeline changed attempt identities')
            successes+=sum(r.status==AttemptStatus.SUCCESS for r in results)
            if pending is not None:
                pending.result()
            pending=pool.submit(write_block,destination/f'block-{ordinal:04d}',results,block_indexes)
        if pending is not None:
            pending.result()
    return dict(generation_seconds=generation_seconds,pipeline_wall_seconds=time.perf_counter()-started,
        successes=successes,storage=dict(coalesced=dict(write_and_checksum_readback_seconds=sum(storage_seconds),
            sealed_shards=len(groups),bytes=sum(p.stat().st_size for p in destination.rglob('*') if p.is_file()))),batches=batches)


def synchronize_pass(output_root, case, repetition):
    group=case.get('synchronization_group')
    if not group:
        return
    folder=output_root/'barriers'/group['id']/f'rep-{repetition:02d}'
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/f'{case["case_id"]}.json',dict(ready_epoch=time.time()))
    deadline=time.monotonic()+3600
    while not all((folder/f'{name}.json').is_file() for name in group['members']):
        if time.monotonic()>deadline:
            raise TimeoutError('Four-GPU pass synchronization timed out')
        time.sleep(.5)


def run(args):
    root = project_path(args.plan).parent
    plan = json.loads(args.plan.read_text())
    runner_sha256 = digest(Path(__file__))
    if plan.get('runner_sha256', runner_sha256) != runner_sha256:
        raise ValueError('Frozen benchmark runner checksum mismatch')
    case = next(c for c in plan['cases'] if c['case_id'] == args.case)
    destination = project_path(args.output) / args.case
    if destination.exists():
        raise ValueError(f'Refusing to overwrite {destination}')
    workload = project_path(plan['workload'])
    if digest(workload) != plan['workload_sha256']:
        raise ValueError('Frozen workload hash mismatch')
    config_path = project_path(root / case['config'])
    if digest(config_path) != case['config_sha256']:
        raise ValueError('Frozen config hash mismatch')
    config = yaml.safe_load(config_path.read_text())
    config['artifact_root'] = project_path(plan['artifact_root']).as_posix()
    repo = project_path(os.environ['CASF_REPO_ROOT'])
    provenance = _source_provenance(repo)
    if plan.get('expected_package_sha256',provenance['python_source_sha256']) != provenance['python_source_sha256']:
        raise ValueError('Pinned generator package checksum changed')
    if os.environ['CASF_SOURCE_COMMIT'] != plan['source_commit']:
        raise ValueError('Frozen generation source commit mismatch')
    rows = load_workload(workload)
    indexes = case['target_indexes']
    if len(set(indexes)) != len(indexes) or any(i < 0 or i >= len(rows) for i in indexes):
        raise ValueError('Invalid or duplicate cohort indexes')
    attempts = int(plan['attempts_per_ligand'])
    specs = [s for i in sorted(indexes) for s in plan_attempts([rows[i]], method='loqi',
             n_attempts=attempts, ordinal_offset=i)]
    all_specs = specs
    destination.mkdir(parents=True)
    total_started = time.perf_counter()
    artifact_hashes={}
    if case.get('verify_model_artifacts'):
        artifact_hashes={name:digest(project_path(Path(config['artifact_root'])/name)) for name in plan['expected_model_sha256']}
        if artifact_hashes!=plan['expected_model_sha256']:
            raise ValueError('Pinned model/config/distribution content hashes changed')
    constructor_started = time.perf_counter()
    generator = LoqiGenerator(config)
    if generator.torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('TF32 is outside this experiment precision contract')
    constructor_seconds = time.perf_counter() - constructor_started
    warmup_started = time.perf_counter()
    generator.warmup(specs[0])
    warmup_seconds = time.perf_counter() - warmup_started
    passes = []
    for repetition in range(int(case.get('repetitions', 1))):
        attempt_start, attempt_stop = pass_attempt_range(case, config, attempts, repetition)
        specs = [s for s in all_specs if attempt_start <= s.attempt_index < attempt_stop]
        synchronize_pass(project_path(args.output),case,repetition)
        active_packing=case.get('packing_by_pass',{}).get(str(repetition),case.get('packing_cap'))
        started_epoch=time.time()
        started = time.perf_counter()
        before = generator.timing_snapshot()
        if case.get('pipeline_block_ligands') and repetition in case.get('pipeline_passes',range(int(case.get('repetitions',1)))):
            output=destination/f'rep-{repetition:02d}'/'coalesced'
            output.mkdir(parents=True)
            stats=generate_with_bounded_writer(generator,specs,rows,sorted(indexes),output/'cohort',config,args.case,
                block_ligands=int(case['pipeline_block_ligands']),packing_cap=active_packing,
                group_by_atoms=bool(case.get('pipeline_group_by_atoms',False)))
            after=generator.timing_snapshot()
            passes.append(dict(repetition=repetition,attempts=len(specs),**stats,
                attempt_index_start=attempt_start,attempt_index_stop=attempt_stop,
                started_epoch=started_epoch,finished_epoch=time.time(),packing_cap=active_packing,
                timing_differences={k:after[k]-before.get(k,0) for k in after
                    if k.endswith('_seconds') and isinstance(after[k],(int,float))},
                peak_gpu_allocated_bytes=after['peak_gpu_allocated_bytes']))
            write_json(destination/'progress.json',dict(status='running',passes=passes))
            print(json.dumps(dict(case=args.case,repetition=repetition,attempts=len(specs),
                generation_seconds=stats['generation_seconds'],pipeline_wall_seconds=stats['pipeline_wall_seconds'],
                storage=stats['storage'],batch_count=len(stats['batches']))),flush=True)
            continue
        if active_packing:
            results, batches = generate_packed(generator, specs, int(active_packing))
        else:
            results, batches = generator.generate(specs), []
        generation_seconds = time.perf_counter() - started
        if [r.spec for r in results] != specs:
            raise ValueError('Generated attempt identities changed')
        storage = {}
        policies = case.get('storage_policies', ['coalesced'])
        for policy in policies:
            storage_started = time.perf_counter()
            output = destination / f'rep-{repetition:02d}' / policy
            output.mkdir(parents=True)
            if policy == 'coalesced':
                write_results(output/'cohort', results, rows, sorted(indexes), config, args.case)
            elif policy == 'per_ligand':
                by_target = defaultdict(list)
                for result in results:
                    by_target[result.spec.target_ordinal].append(result)
                for i in sorted(indexes):
                    write_results(output/f'target-{i:04d}', by_target[i], rows, [i], config, args.case)
            else:
                raise ValueError(f'Unknown storage policy: {policy}')
            storage[policy] = dict(write_and_checksum_readback_seconds=time.perf_counter()-storage_started,
                sealed_shards=1 if policy == 'coalesced' else len(indexes),
                bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
        after = generator.timing_snapshot()
        passes.append(dict(repetition=repetition, attempts=len(results),
            attempt_index_start=attempt_start,attempt_index_stop=attempt_stop,
            successes=sum(r.status==AttemptStatus.SUCCESS for r in results),
            generation_seconds=generation_seconds, storage=storage, batches=batches,
            started_epoch=started_epoch,finished_epoch=time.time(),pipeline_wall_seconds=time.perf_counter()-started,
            packing_cap=active_packing,
            timing_differences={k:after[k]-before.get(k,0) for k in after
                if k.endswith('_seconds') and isinstance(after[k],(int,float))},
            peak_gpu_allocated_bytes=after['peak_gpu_allocated_bytes']))
        write_json(destination/'progress.json',dict(status='running',passes=passes))
        print(json.dumps(dict(case=args.case, repetition=repetition, generation_seconds=generation_seconds,
                             attempts=len(results), storage=storage)), flush=True)
    summary = dict(status='complete', case=case, plan_sha256=digest(args.plan),
        runner_sha256=runner_sha256,runner_source_commit=plan.get('runner_source_commit'),
        workload_sha256=digest(workload), source_commit=plan['source_commit'], source_provenance=provenance,
        config=config, environment_lock_sha256=digest(repo/'envs/loqi/uv.lock'),
        actual_model_artifact_sha256=artifact_hashes,
        artifact_manifest_sha256=digest(repo/'deployment/artifact_manifests/chembl34_inference_artifacts_v1.json'),
        constructor_seconds=constructor_seconds, warmup_seconds=warmup_seconds,
        precision_backend=dict(tf32_matmul_allowed=generator.torch.backends.cuda.matmul.allow_tf32,
            fp32_matmul_precision=generator.torch.get_float32_matmul_precision(),
            master_parameter_dtypes=sorted({str(p.dtype) for p in generator.model.parameters()})),
        total_seconds=time.perf_counter()-total_started, passes=passes, hardware=_gpu_metadata(),
        scheduler={k:os.environ.get(k) for k in ('SLURM_JOB_ID','SLURM_LOCALID','CUDA_VISIBLE_DEVICES')},
        sampling_contract=dict(steps=25, postprocessing='none', refill_failures=False,
            individual_attempt_seeds_unchanged=True,
            batch_seed_policy='existing batch_seed over actual batch; packing changes joint RNG stream'),
        repeated_seeds_not_independent_replicates=not bool(case.get('distinct_attempt_chunks',False)),
        distinct_attempt_indexes_across_passes=bool(case.get('distinct_attempt_chunks',False)))
    write_json(destination/'summary.json',summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
