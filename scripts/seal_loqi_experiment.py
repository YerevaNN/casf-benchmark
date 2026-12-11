"""Cross-site reconcile a terminal LoQI experiment and seal its evidence on YSU."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','IdentitiesOnly=yes',
     '-i','/home/mbedrosian/.ssh/codex-keys/firebird_ed25519']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root',type=Path,required=True)
    p.add_argument('--job-id',required=True)
    a=p.parse_args()
    root=a.experiment_root.resolve()
    run=root/'runs'/f'job-{a.job_id}'
    if not run.is_dir() or (root/'RECONCILED_COMPLETION.json').exists():
        raise ValueError('Missing run or already sealed completion report')
    remote='/mnt/fs2/casf-chembl34/experiments/'+root.name
    plan=json.loads((root/'plan.json').read_text())
    kind='cases' if 'cases' in plan else 'candidates'
    names=[c.get('case_id',c.get('candidate_id')) for c in plan[kind]]
    summaries=[json.loads((run/name/'summary.json').read_text()) for name in names]
    if any(s['status']!='complete' for s in summaries):
        raise ValueError('Incomplete candidate')
    check=subprocess.run(['rsync','-rctn','--omit-dir-times','--itemize-changes','--exclude=cache/','--exclude=*.partial',
        '-e',' '.join(SSH),f'hrant@46.70.194.14:{remote}/runs/job-{a.job_id}/',str(run)+'/'],
        capture_output=True,text=True,timeout=900,check=True)
    (root/'transfer_checksum_dry_run.txt').write_text(check.stdout)
    if check.stdout.strip():
        raise ValueError('Cross-site checksum differences remain')
    accounting=subprocess.run([*SSH,'hrant@46.70.194.14',f'sacct -j {a.job_id} -n -X -P '
        '--format=JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES%120'],capture_output=True,text=True,check=True,timeout=60).stdout
    parts=next(line for line in accounting.splitlines() if line.startswith(a.job_id+'|')).split('|')
    if parts[1:3]!=['COMPLETED','0:0']:
        raise ValueError('Scheduler did not report successful completion')
    audits=list(root.glob('audit-*/QUALITY_REPORT.json'))
    if not audits or any(json.loads(path.read_text())['status']!='audit_complete' for path in audits):
        raise ValueError('Terminal audit missing')
    for name,s in zip(names,summaries):
        if 'source_commit' in s:
            if s['source_commit']!=plan['source_commit']:
                raise ValueError('Source identity mismatch')
        else:
            benchmarks=list((run/name).glob('workers/*/benchmark.json'))
            if len(benchmarks)!=1:
                raise ValueError('Missing resident worker provenance')
            benchmark=json.loads(benchmarks[0].read_text())
            if benchmark['git_commit']!=plan['generation_source_commit']:
                raise ValueError('Source identity mismatch')
            if benchmark['source_provenance']['python_source_sha256']!='16107779cabfa24515b0bc5a65ab4723f699447b182598b7af754cf2a84d4ee8':
                raise ValueError('Cache-reuse package source hash mismatch')
    attempts=sum(sum(p['attempts'] for p in s['passes']) if 'passes' in s else s['attempts'] for s in summaries)
    result=dict(status='experiment_complete',job_id=a.job_id,observed_utc=datetime.now(timezone.utc).isoformat(),
        scientific_attempts=attempts,extra_storage_policy_copies_not_counted_as_attempts=True,
        allocated_b200_count=4,allocated_b200_hours=int(parts[5])*4/3600,scheduler_accounting=accounting,
        cross_site_checksums_match=True,quality_reports=[str(p.relative_to(root)) for p in audits],
        automatic_production_promotion=False,plan_sha256=digest(root/'plan.json'))
    (root/'RECONCILED_COMPLETION.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name not in
        ('reproducibility.sha256','MONITOR_STATUS.json','MONITOR_EVENTS.jsonl') and
        '__pycache__' not in p.parts and not p.name.endswith('.partial'))
    manifest=root/'reproducibility.sha256'
    manifest.write_text(''.join(f'{digest(p)}  {p.relative_to(root)}\n' for p in files))
    subprocess.run(['sha256sum','--quiet','-c',manifest.name],cwd=root,check=True)
    print(json.dumps(dict(status=result['status'],attempts=attempts,sealed_files=len(files))))


if __name__=='__main__':
    main()
