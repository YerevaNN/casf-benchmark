#!/usr/bin/env python3
"""Copy and hash selected coordinate inputs into a new external data bundle."""
import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume',action='store_true',help='Verify and reuse existing files in this bundle; never replace changed files')
    args=p.parse_args()
    if args.output.exists() and not args.resume:p.error('Output exists; choose a new path or use --resume.')
    if args.resume and not (args.output/'manifest.json').exists():p.error('Resume requires an existing bundle manifest.')
    args.output.mkdir(parents=True,exist_ok=args.resume)
    records=json.loads(gzip.decompress(args.manifest.read_bytes()) if args.manifest.suffix == '.gz' else args.manifest.read_bytes())
    missing=[r for r in records if not r['exists']]
    def copy(r):
        target=args.output/r['relative_path']
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            with target.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
            if h!=r['sha256']:raise ValueError(f'Existing file changed: {target}')
        else:
            temporary=target.with_name(target.name+'.partial')
            shutil.copyfile(r['source'],temporary)
            with temporary.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
            if h!=r['sha256']:raise ValueError(f'Hash mismatch: {temporary}')
            temporary.replace(target)
        return r
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        copied=list(pool.map(copy,[r for r in records if r['exists']]))
    (args.output/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    (args.output/'checksums.sha256').write_text(''.join(r['sha256']+'  '+r['relative_path']+'\n' for r in copied))
    (args.output/'status.json').write_text(json.dumps(dict(files=len(copied),bytes=sum(r['bytes'] for r in copied),missing=missing),indent=2)+'\n')
    print(len(copied),'verified copies;',len(missing),'unresolved entries')

if __name__=='__main__':main()
