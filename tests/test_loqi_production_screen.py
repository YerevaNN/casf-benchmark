import importlib.util
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from casf_benchmark.pilot.loqi import LoqiGenerator
from casf_benchmark.pilot.schema import AttemptResult, AttemptStatus, AttemptDetail, plan_attempts
from casf_benchmark.pilot.storage import read_binary_shard

SPEC = importlib.util.spec_from_file_location('production_screen', Path(__file__).parents[1]/'scripts/run_loqi_production_screen.py')
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)


def test_distinct_attempt_chunks_preserve_full_budget_and_original_seeds():
    rows=[dict(topology_id='mol-a',generator_prompt_smiles='CC',heavy_atom_count='2',
               total_atom_count='8',rotatable_bond_count='0')]
    full=plan_attempts(rows,method='loqi',n_attempts=1000)
    case=dict(distinct_attempt_chunks=True,repetitions=10)
    collected=[]
    for repetition in range(10):
        lower,upper=screen.pass_attempt_range(case,dict(benchmark_request_chunk_size=100),1000,repetition)
        selected=[s for s in full if lower <= s.attempt_index < upper]
        assert len(selected)==100
        collected.extend(selected)
    assert collected==full
    assert len({s.seed for s in collected})==1000
    assert screen.pass_attempt_range({}, {}, 100, 3)==(0,100)
    with pytest.raises(ValueError,match='exactly cover'):
        screen.pass_attempt_range(case,dict(benchmark_request_chunk_size=100),999,0)


def test_audit_accepts_disjoint_chunks_and_rejects_replayed_indexes(tmp_path):
    rows=[dict(topology_id='mol-a',generator_prompt_smiles='CC',heavy_atom_count='2',
               total_atom_count='8',rotatable_bond_count='0')]
    full=plan_attempts(rows,method='loqi',n_attempts=4)
    root=tmp_path/'case'
    passes=[]
    for rep in range(2):
        selected=full[rep*2:(rep+1)*2]
        results=[AttemptResult(s,AttemptStatus.SUCCESS,AttemptDetail.NONE,np.zeros((8,3),dtype=np.float32)) for s in selected]
        screen.write_results(root/f'rep-{rep:02d}/coalesced/cohort',results,rows,[0],{},'test')
        passes.append(dict(repetition=rep,attempt_index_start=rep*2,attempt_index_stop=(rep+1)*2))
    summary=dict(status='complete',config={},case=dict(target_indexes=[0],distinct_attempt_chunks=True),passes=passes)
    (root/'summary.json').write_text(json.dumps(summary))
    spec=importlib.util.spec_from_file_location('chunk_audit',Path(__file__).parents[1]/'scripts/audit_loqi_production_screen.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    _,_,observed=audit.inspect_case((str(root),rows,4))
    assert [p['targets'][0]['attempts'] for p in observed]==[2,2]
    summary['passes'][1]['attempt_index_start']=0
    (root/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='Duplicate, missing'):
        audit.inspect_case((str(root),rows,4))


def test_merge_distinct_attempt_chunks_counts_outputs_once_and_keeps_makespan():
    spec=importlib.util.spec_from_file_location('merge_audit',Path(__file__).parents[1]/'scripts/audit_loqi_production_screen.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    timings=[dict(repetition=i,started_epoch=10+i*6,finished_epoch=15+i*6,generation_seconds=4.,
        storage=dict(coalesced=dict(write_and_checksum_readback_seconds=.5,sealed_shards=1,bytes=20))) for i in range(2)]
    passes=[dict(repetition=i,targets={0:dict(topology_id='mol-a',attempts=2,successes=2,
        flags={'non_finite':0},pools={'core_geometry':np.ones((2,2,3))*i})}) for i in range(2)]
    summary=dict(case={'distinct_attempt_chunks':True},passes=timings)
    merged,values=audit.merge_attempt_chunks(summary,passes)
    assert merged['passes'][0]['pipeline_wall_seconds']==11
    assert merged['passes'][0]['storage']['coalesced']['bytes']==40
    assert values[0]['targets'][0]['attempts']==4
    assert values[0]['targets'][0]['pools']['core_geometry'].shape==(4,2,3)
    summary['case']['distinct_attempt_chunks']=False
    with pytest.raises(ValueError,match='Only verified'):
        audit.merge_attempt_chunks(summary,passes)


@pytest.mark.parametrize('scope', ['egnn','dit'])
def test_bf16_factoring_is_explicit_and_rejects_other_precision_scopes(scope):
    config = yaml.safe_load((Path(__file__).parents[1]/'deployment/configs/firebird_loqi_opt_factored_both_prod200_v1.yaml').read_text())
    config.update(precision='bfloat16', precision_scope='full_model',
        egnn_message_projection='upstream_concat', dit_message_projection='upstream_concat')
    config[f'{scope}_message_projection'] = 'factored_invariant_bf16'
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = config
    generator._validate_options()
    generator.config['precision'] = 'float32'
    with pytest.raises(ValueError, match='matching precision'):
        generator._validate_options()
    generator.config.update(precision='bfloat16',precision_scope='dit_features')
    with pytest.raises(ValueError, match='matching precision'):
        generator._validate_options()


def test_same_size_packing_never_pads_or_mixes_atom_counts():
    specs = [SimpleNamespace(total_atom_count=n,identity=i) for i,n in enumerate([20,50,20,50,20,80])]
    batches = screen.same_size_batches(specs,dict(reference_batch_size=1024, reference_size=50, max_batch_size=1024),2)
    assert sorted(s.identity for b in batches for s in b) == list(range(6))
    assert all(len(b)<=2 and len({s.total_atom_count for s in b})==1 for b in batches)
    assert [[s.identity for s in b] for b in batches] == [[0,2],[4],[1,3],[5]]


def test_packing_respects_quadratic_capacity():
    specs = [SimpleNamespace(total_atom_count=200) for _ in range(100)]
    batches = screen.same_size_batches(specs,dict(reference_batch_size=1024, reference_size=50, max_batch_size=1024),400)
    assert [len(b) for b in batches] == [64,36]


def test_coalesced_storage_preserves_global_ordinals_seeds_and_coordinates(tmp_path):
    rows=[dict(topology_id=f'mol-{i}',generator_prompt_smiles='CC',heavy_atom_count='2',
               total_atom_count='8',rotatable_bond_count='0') for i in range(4)]
    specs=[s for i in (1,3) for s in plan_attempts([rows[i]],method='loqi',n_attempts=2,ordinal_offset=i)]
    results=[AttemptResult(s,AttemptStatus.SUCCESS,AttemptDetail.NONE,np.full((8,3),i,dtype=np.float32))
             for i,s in enumerate(specs)]
    screen.write_results(tmp_path/'cohort',results,rows,[1,3],{},'test')
    metadata,records,coordinates=read_binary_shard(tmp_path/'cohort')
    assert list(records['target_ordinal']) == [1,1,3,3]
    assert list(records['seed']) == [s.seed for s in specs]
    assert [t['method_attempts'] for t in metadata['targets']] == [2,2]
    assert np.array_equal(coordinates,np.concatenate([r.coords for r in results]))


def test_bounded_writer_matches_synchronous_storage_exactly(tmp_path):
    rows=[dict(topology_id=f'mol-{i}',generator_prompt_smiles='CC',heavy_atom_count='2',
               total_atom_count='8',rotatable_bond_count='0') for i in range(5)]
    specs=[s for i,row in enumerate(rows) for s in plan_attempts([row],method='loqi',n_attempts=3,ordinal_offset=i)]
    def generate(block):
        return [AttemptResult(s,AttemptStatus.SUCCESS,AttemptDetail.NONE,
                    np.full((8,3),s.target_ordinal*10+s.attempt_index,dtype=np.float32)) for s in block]
    screen.write_results(tmp_path/'sync',generate(specs),rows,list(range(5)),{},'test')
    stats=screen.generate_with_bounded_writer(SimpleNamespace(generate=generate),specs,rows,list(range(5)),
        tmp_path/'async',{},'test',block_ligands=2)
    a,ar,ac=read_binary_shard(tmp_path/'sync')
    b,br,bc=read_binary_shard(tmp_path/'async')
    assert np.array_equal(ar,br) and np.array_equal(ac,bc)
    assert a['coords_stored_sha256']==b['coords_stored_sha256']
    assert stats['pipeline_wall_seconds']>=stats['generation_seconds']


def test_bounded_writer_retains_failed_attempts_without_refilling(tmp_path):
    rows=[dict(topology_id='mol-a',generator_prompt_smiles='CC',heavy_atom_count='2',
               total_atom_count='8',rotatable_bond_count='0')]
    specs=plan_attempts(rows,method='loqi',n_attempts=2)
    def generate(block):
        return [AttemptResult(block[0],AttemptStatus.SUCCESS,AttemptDetail.NONE,np.zeros((8,3),dtype=np.float32)),
                AttemptResult(block[1],AttemptStatus.TIMEOUT_OR_RESOURCE,AttemptDetail.RESOURCE,None)]
    stats=screen.generate_with_bounded_writer(SimpleNamespace(generate=generate),specs,rows,[0],
        tmp_path/'attempts',{},'test',block_ligands=1)
    metadata,records,coordinates=read_binary_shard(tmp_path/'attempts')
    assert stats['successes']==1 and metadata['n_attempts']==2 and metadata['n_failure']==1
    assert list(records['attempt_index'])==[0,1] and len(coordinates)==8


def test_grouped_shards_keep_global_identity_despite_atom_count_order(tmp_path):
    rows=[dict(topology_id=f'mol-{i}',generator_prompt_smiles='CCC' if i%2==0 else 'CC',
        heavy_atom_count='3' if i%2==0 else '2',total_atom_count='11' if i%2==0 else '8',
        rotatable_bond_count='0') for i in range(4)]
    specs=[s for i,row in enumerate(rows) for s in plan_attempts([row],method='loqi',n_attempts=2,ordinal_offset=i)]
    def generate(block):
        results=[]
        for s in block:
            xyz=np.zeros((s.total_atom_count,3),dtype=np.float32)
            xyz[:s.heavy_atom_count,0]=np.arange(s.heavy_atom_count)*1.5
            results.append(AttemptResult(s,AttemptStatus.SUCCESS,AttemptDetail.NONE,xyz))
        return results
    case=tmp_path/'case'
    stats=screen.generate_with_bounded_writer(SimpleNamespace(generate=generate),specs,rows,list(range(4)),
        case/'rep-00/coalesced/cohort',{},'test',block_ligands=1,group_by_atoms=True)
    assert stats['storage']['coalesced']['sealed_shards']==4
    summary=dict(status='complete',config={},case={'target_indexes':list(range(4))},passes=[dict(repetition=0)])
    (case/'summary.json').write_text(json.dumps(summary))
    spec=importlib.util.spec_from_file_location('grouped_audit',Path(__file__).parents[1]/'scripts/audit_loqi_production_screen.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    _,_,passes=audit.inspect_case((str(case),rows,2))
    assert sorted(passes[0]['targets'])==list(range(4))
    assert all(t['successes']==2 for t in passes[0]['targets'].values())


def test_four_gpu_aggregation_uses_actual_makespan_and_rejects_duplicate_ligands():
    spec=importlib.util.spec_from_file_location('production_audit',Path(__file__).parents[1]/'scripts/audit_loqi_production_screen.py')
    audit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    def worker(index,start,end):
        timing=dict(repetition=0,started_epoch=start,finished_epoch=end,generation_seconds=5.,
            storage={'coalesced':dict(write_and_checksum_readback_seconds=.3,sealed_shards=1,bytes=100)})
        return dict(config={'precision':'bfloat16'},passes=[timing],total_seconds=10.),[dict(repetition=0,targets={index:{}})]
    summary,passes=audit.combine_workers([worker(0,10.,15.),worker(1,10.5,17.)])
    assert summary['passes'][0]['pipeline_wall_seconds']==7.
    assert sorted(passes[0]['targets'])==[0,1]
    with pytest.raises(ValueError,match='Duplicate ligand'):
        audit.combine_workers([worker(0,10.,15.),worker(0,10.5,17.)])


def test_reference_defined_diversity_mask_never_hides_candidate_assessability_loss():
    spec=importlib.util.spec_from_file_location('diversity_audit',Path(__file__).parents[1]/'scripts/audit_loqi_production_screen.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    diversity={'core_geometry':dict(unassessable_ligands=1,reference_unassessable_ligands=1,
        candidate_assessability_losses=0,cluster_relative_change={'1.0':{'lower_95':-.01}})}
    contract=dict(minimum_cluster_ratio=.95)
    assert not audit.diversity_noninferiority_supported(diversity,contract)
    contract['allow_reference_unassessable_diversity']=True
    assert audit.diversity_noninferiority_supported(diversity,contract)
    diversity['core_geometry']['candidate_assessability_losses']=1
    assert not audit.diversity_noninferiority_supported(diversity,contract)
    diversity['core_geometry'].update(candidate_assessability_losses=0,cluster_relative_change={})
    assert not audit.diversity_noninferiority_supported(diversity,contract)


def test_quality_reference_maps_by_identity_while_timing_counts_entire_cohort(tmp_path):
    def workload(name,identities):
        rows=[dict(topology_id=identity,generator_prompt_smiles='CC',heavy_atom_count='2',
                   total_atom_count='8',rotatable_bond_count='0') for identity in identities]
        path=tmp_path/f'{name}.csv'
        with path.open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return rows,path,hashlib.sha256(path.read_bytes()).hexdigest()
    reference_rows,reference_csv,reference_hash=workload('reference',['mol-a'])
    rows,main_csv,main_hash=workload('main',['mol-x','mol-a'])
    run=tmp_path/'runs';run.mkdir()
    reference=tmp_path/'fp32-reference'
    def case(root,selected_rows,workload_hash):
        config={'precision':'float32'}
        specs=[s for i,row in enumerate(selected_rows) for s in plan_attempts([row],method='loqi',n_attempts=2,ordinal_offset=i)]
        coords=np.zeros((8,3),dtype=np.float32);coords[1,0]=1.5
        results=[AttemptResult(s,AttemptStatus.SUCCESS,AttemptDetail.NONE,coords.copy()) for s in specs]
        destination=root/'rep-00/coalesced';destination.mkdir(parents=True)
        screen.write_results(destination/'cohort',results,selected_rows,list(range(len(selected_rows))),config,root.name)
        summary=dict(status='complete',config=config,workload_sha256=workload_hash,
            case={'target_indexes':list(range(len(selected_rows)))},
            passes=[dict(repetition=0,generation_seconds=None if root==reference else 1.,storage={'coalesced':dict(write_and_checksum_readback_seconds=.1)})])
        (root/'summary.json').write_text(json.dumps(summary))
    case(reference,reference_rows,reference_hash)
    case(run/'candidate',rows,main_hash)
    plan=dict(workload_sha256=main_hash,attempts_per_ligand=2,cases=[{'case_id':'candidate'}],
        quality_contract=dict(full_cohort_ligands=1,noninferiority_margin_absolute=.01,minimum_cluster_ratio=.95))
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(Path(__file__).parents[1]/'scripts/audit_loqi_production_screen.py'),
        '--experiment-root',str(tmp_path),'--run-root',str(run),'--workload',str(main_csv),
        '--reference-root',str(reference),'--reference-workload',str(reference_csv),
        '--output',str(tmp_path/'audit'),'--workers','2'],check=True,env=environment,capture_output=True,text=True)
    report=json.loads((tmp_path/'audit/QUALITY_REPORT.json').read_text())
    result=report['summary']['candidate'][0]
    assert result['quality_screen_passed'] is True
    assert result['attempts']==4 and result['quality_sample_attempts']==2
    assert result['attempts_per_generation_second']==4.
    assert report['summary']['fp32-reference'][0]['attempts_per_generation_second'] is None
