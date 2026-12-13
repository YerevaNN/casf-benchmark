#!/usr/bin/env python3
"""Check every selected CASF SDF record count against the paper's per-entry data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.output.exists():p.error('Output exists.')
    args.output.mkdir(parents=True)
    raw=args.manifest.read_bytes()
    inventory=json.loads(gzip.decompress(raw) if args.manifest.suffix=='.gz' else raw)
    expected={}
    for panel,file in [('core','figure-data/candidates/core-entries.csv'),('ref','results-data/ref-panel/per-entry.csv')]:
        for row in pd.read_csv(ROOT/'paper/current'/file).to_dict('records'):
            expected[panel,row['method'],row['mol_id']]=int(row['post_pb_confs'])
    runs=json.loads((ROOT/'paper/current/results-data/qwen-size-representation/sources.json').read_text())['runs']
    for row in pd.read_csv(ROOT/'paper/current/results-data/qwen-size-representation/casf-per-entry.csv').to_dict('records'):
        expected['ref',runs[row['model']][0]+'_fixed',row['mol_id']]=int(row['pb_pass_confs'])
    records=[r for r in inventory if r['exists'] and r['role']=='evaluated_pool' and r['source'].endswith('.sdf')]
    def check(r):
        path=args.data_root/r['relative_path']
        # Count complete SD records, without changing atom order or coordinates.
        data=path.read_bytes()
        count=data.count(b'\n$$$$\n')+data.count(b'\n$$$$\r\n')
        if data.endswith(b'\n$$$$') or data.endswith(b'\n$$$$\r'):count+=1
        old=expected[r['panel'],r['method'],r['molecule']]
        return dict(panel=r['panel'],method=r['method'],molecule=r['molecule'],expected=old,actual=count,match=count==old)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(check,records))
    pd.DataFrame(rows).to_csv(args.output/'comparison.csv',index=False)
    report=dict(pools=len(rows),conformers=sum(r['actual'] for r in rows),mismatches=sum(not r['match'] for r in rows))
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
    return bool(report['mismatches'])

if __name__=='__main__':raise SystemExit(main())
