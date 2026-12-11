"""Seal a reproducible four-B200 screen for 100-attempt LoQI throughput."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import yaml


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo, previous, destination, remote, stage, winner_config=None, packing_cap=None,
            workload_kind='optimization_100'):
    if destination.exists():
        raise ValueError(f'Refusing to overwrite {destination}')
    workload_root=Path('/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/workloads')
    if stage=='capacity':
        workload_kind='primary_1k'
    workload=workload_root/workload_kind/'workload.csv'
    rows=list(csv.DictReader(workload.open()))
    frozen=workload_root/'optimization_100/workload.csv'
    if digest(frozen)!='bae1fece90d607ca2ac0654e9d55ff65665c9e0b1623c06cf222892f43487f58':
        raise ValueError('Frozen quality cohort mismatch')
    if len(rows)!=(100 if workload_kind=='optimization_100' else 1000):
        raise ValueError('Unexpected frozen workload size')
    by_identity={r['topology_id']:r for r in rows}
    if len(by_identity)!=len(rows):
        raise ValueError('Duplicate workload identities')
    for reference in csv.DictReader(frozen.open()):
        actual=by_identity[reference['topology_id']]
        if any(actual[k]!=reference[k] for k in ('generator_prompt_smiles','heavy_atom_count','total_atom_count')):
            raise ValueError('Primary workload changed a frozen quality ligand')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip():
        raise ValueError('Commit all experiment source before preparing a sealed plan')
    (destination/'configs').mkdir(parents=True)
    (destination/'launch').mkdir()
    base=yaml.safe_load((previous/'configs/bf16-full.yaml').read_text())
    base['benchmark_request_chunk_size']=100
    if stage=='eager':
        base['execution']='eager'
        policies=[('bf16-baseline',0,{},None),
            ('bf16-egnn',1,dict(egnn_message_projection='factored_invariant_bf16'),None),
            ('bf16-dit',2,dict(dit_message_projection='factored_invariant_bf16'),None),
            ('bf16-both',3,dict(egnn_message_projection='factored_invariant_bf16',dit_message_projection='factored_invariant_bf16'),None),
            ('fp32-reference',0,dict(precision='float32',egnn_message_projection='factored_invariant_fp32',dit_message_projection='factored_invariant_fp32'),None),
            ('bf16-pack200',1,{},200),('bf16-pack400',2,{},400)]
    elif stage=='compiled':
        # Short representative compiled timing screen; quality qualification uses
        # the full cohort, never this engineering subset alone.
        base['execution']='compile_dynamics'
        policies=[('bf16-baseline',0,{},None),
            ('bf16-egnn',1,dict(egnn_message_projection='factored_invariant_bf16'),None),
            ('bf16-dit',2,dict(dit_message_projection='factored_invariant_bf16'),None),
            ('bf16-both',3,dict(egnn_message_projection='factored_invariant_bf16',dit_message_projection='factored_invariant_bf16'),None),
            ('bf16-pack200',0,{},200),('bf16-pack400',1,{},400),
            ('bf16-both-pack200',2,dict(egnn_message_projection='factored_invariant_bf16',dit_message_projection='factored_invariant_bf16'),200),
            ('bf16-both-pack400',3,dict(egnn_message_projection='factored_invariant_bf16',dit_message_projection='factored_invariant_bf16'),400)]
    elif stage=='capacity':
        base['execution']='compile_dynamics'
        selected=yaml.safe_load(Path(winner_config).read_text()) if winner_config else base
        projections={key:selected[key] for key in ('egnn_message_projection','dit_message_projection')}
        factored=any(value!='upstream_concat' for value in projections.values())
        policies=[('bf16-pack400',0,{},400),('bf16-pack1024',1,{},1024),
            ('winner-capacity',2,dict(projections,**({} if factored else dict(reference_batch_size=2048,max_batch_size=2048))),1024 if factored else 2048),
            ('winner-capacity-large',3,dict(projections,reference_batch_size=2048 if factored else 4096,max_batch_size=2048),2048)]
    else:
        if winner_config is None:
            raise ValueError('Confirmation requires an explicitly selected winner config')
        base=yaml.safe_load(Path(winner_config).read_text())
        policies=[(f'winner-slot-{slot}',slot,{},packing_cap) for slot in range(4)]
    indexes=list(range(len(rows)))
    if stage in ('compiled','capacity'):
        counts=Counter(int(row['total_atom_count']) for row in rows)
        shapes=sorted(counts)
        chosen={shapes[round(q*(len(shapes)-1))] for q in (0,.25,.5,.75,1)}
        chosen.update(sorted(counts,key=lambda n:(-counts[n],n))[:3])
        indexes=[i for i,row in enumerate(rows) if int(row['total_atom_count']) in chosen]
    cases=[]
    partitions=None
    if stage=='confirm':
        from run_loqi_process_screen import _partition_panel_by_atom_count
        partitions=_partition_panel_by_atom_count(list(range(len(rows))),rows,4)
    for name,slot,changes,packing in policies:
        config=dict(base,**changes)
        config_path=destination/'configs'/f'{name}.yaml'
        config_path.write_text(yaml.safe_dump(config,sort_keys=False))
        cases.append(dict(case_id=name,slot=slot,config=f'configs/{name}.yaml',
            config_sha256=digest(config_path),target_indexes=partitions[slot] if partitions else indexes,packing_cap=packing,
            repetitions=1 if stage=='eager' else 6 if stage=='confirm' else 2,
            storage_policies=['per_ligand','coalesced'] if stage=='eager' else ['coalesced']))
        if stage=='confirm':
            cases[-1].update(pipeline_block_ligands=64,pipeline_group_by_atoms=True,pipeline_passes=[4,5],
                packing_by_pass={str(i):None if i<2 else packing_cap for i in range(6)},
                verify_model_artifacts=slot==0,
                synchronization_group=dict(id='four-gpu-confirmation',members=[f'winner-slot-{i}' for i in range(4)]))
    package=repo/'src/casf_benchmark'
    source_hash=hashlib.sha256()
    for path in sorted(package.rglob('*.py')):
        if '__pycache__' not in path.parts:
            source_hash.update(path.relative_to(package).as_posix().encode()+b'\0'+path.read_bytes()+b'\0')
    cache_key=source_hash.hexdigest()+'-'+digest(repo/'envs/loqi/uv.lock')[:16]+'-sm100'
    plan=dict(format_version=1,experiment_id=destination.name,stage=stage,source_commit=commit,
        compiler_cache_root=f'/mnt/fs2/casf-chembl34/compiled-cache/loqi-production100/{cache_key}',
        engineering_subset_is_not_full_cohort_quality_qualification=stage in ('compiled','capacity'),
        attempts_per_ligand=100,workload=f'/mnt/fs2/casf-chembl34/releases/firebird_b200_v6/workloads/{workload_kind}/workload.csv',
        workload_sha256=digest(workload),artifact_root='/mnt/fs2/casf-chembl34/releases/firebird_b200_v6/artifacts/chembl34_inference_v1',
        cases=cases,maximum_gpus=4,node='b200-4c',output_storage_comparison_uses_identical_coordinates=True,
        quality_contract=dict(reference='fp32-reference',full_cohort_ligands=100,
            paired_ligand_bootstrap_samples=10000,noninferiority_margin_absolute=.01,
            minimum_cluster_ratio=.95,raw_rmsd_rejection_gate=False,automatic_production_promotion=False,
            no_postprocessing=True,weights_and_25_step_schedule_unchanged=True),
        packing_contract='Only equal atom counts, no padding or extra attempts; existing deterministic batch_seed over actual batch; changed joint RNG stream requires quality audit')
    if stage=='confirm':
        plan['qualification_groups']={'best-four-gpu':[f'winner-slot-{i}' for i in range(4)]}
        plan['pass_contract']=['isolated-first-use','isolated-warm','packed-first-use','packed-warm',
                              'packed-bounded-async-first-use','packed-bounded-async-warm']
        plan['selection_contract']='Select the fastest full-100-quality-passing warm mode; retain isolated mode as a qualified fallback'
        plan['selected_config_sha256']=digest(Path(winner_config))
        plan['expected_model_sha256']=json.loads((previous/'ARTIFACT_VERIFICATION.json').read_text())['hashes']
    (destination/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    slot_script='''#!/bin/bash
set -euo pipefail
source "${CASF_RELEASE_ROOT:?}/launch/inference_firebird_shared_storage_env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CASF_REPO_ROOT:?}/src"
slot="${SLURM_LOCALID:?}"
cases="$("${CASF_ENV_ROOT:?}/loqi/bin/python" -c 'import json,os; p=json.load(open(os.environ["CASF_EXPERIMENT_PLAN"])); print(" ".join(c["case_id"] for c in p["cases"] if c["slot"]==int(os.environ["SLURM_LOCALID"])))')"
cache_root="$("${CASF_ENV_ROOT}/loqi/bin/python" -c 'import json,os; print(json.load(open(os.environ["CASF_EXPERIMENT_PLAN"]))["compiler_cache_root"])')"
for case_id in ${cases}; do
  casf_verify_writable_directory "${cache_root}/torchinductor" compiler-cache
  casf_verify_writable_directory "${cache_root}/triton" triton-cache
  export TORCHINDUCTOR_CACHE_DIR="${cache_root}/torchinductor"
  export TRITON_CACHE_DIR="${cache_root}/triton"
  "${CASF_ENV_ROOT}/loqi/bin/python" "${CASF_REPO_ROOT}/scripts/run_loqi_production_screen.py" \\
    --plan "${CASF_EXPERIMENT_PLAN}" --case "${case_id}" --output "${CASF_EXPERIMENT_OUTPUT}"
done
'''
    (destination/'launch/slot.sh').write_text(slot_script)
    launcher=(previous/'launch/run.sbatch').read_text().replace('loqi-bf16-full100-qc',f'loqi-prod100-{stage}')
    launcher=launcher.replace('set -euo pipefail','set -euo pipefail\n'
        f'export CASF_SOURCE_COMMIT={commit}\n'
        'export PYTHONPATH="${CASF_REPO_ROOT:?}/src"')
    launcher=launcher.replace('"${experiment_root}/launch/inference_firebird_loqi_process_screen_slot.sh"',
        'bash "${experiment_root}/launch/slot.sh"')
    (destination/'launch/run.sbatch').write_text(launcher)
    files=sorted(p for p in destination.rglob('*') if p.is_file())
    (destination/'checksums.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(destination)}\n' for p in files))
    print(json.dumps(dict(experiment_root=str(destination),remote_root=remote,source_commit=commit,
                         cases=len(cases),attempts=sum(len(c['target_indexes'])*100*c['repetitions'] for c in cases))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--remote',required=True)
    p.add_argument('--stage',choices=['eager','compiled','capacity','confirm'],required=True)
    p.add_argument('--winner-config',type=Path)
    p.add_argument('--packing-cap',type=int)
    p.add_argument('--workload-kind',choices=['optimization_100','primary_1k'],default='optimization_100')
    a=p.parse_args()
    prepare(a.repo,a.previous,a.destination,a.remote,a.stage,a.winner_config,a.packing_cap,a.workload_kind)
