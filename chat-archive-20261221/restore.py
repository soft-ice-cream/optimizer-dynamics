"""Recover only the indexed bytes of this private snapshot. Python 3.11+, optional gh CLI."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import zipfile

TAG='research-snapshot-20261221'
INDEX='18f7df31acf3aa8e6a1db9845788dfd09e82ef14e3dcadb54f0eea34280ac194'
VOLUMES=json.loads((Path(__file__).parent/'volumes.json').read_text(encoding='utf8'))

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def fetch(repo,name,folder,want,offline):
    dest=folder/name
    if not dest.exists():
        if offline:
            raise FileNotFoundError(dest)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            subprocess.run(['gh','release','download',TAG,'--repo','soft-ice-cream/'+repo,
                            '--pattern',name,'--dir',temp],check=True)
            p=Path(temp)/name
            check(digest(p)==want,name)
            check(not dest.exists(),str(dest))
            p.rename(dest)
    check(dest.is_file() and digest(dest)==want,name)
    return dest

def safe_target(base,name):
    p=PurePosixPath(name)
    check(not p.is_absolute() and '..' not in p.parts and ':' not in name and chr(92) not in name,name)
    target=base.joinpath(*p.parts)
    check(target.resolve()==target and target.is_relative_to(base),name)
    return target

def save_one(target,stream,h,size):
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        p=Path(tmp)/'new'
        with p.open('xb') as out:
            shutil.copyfileobj(stream,out,2**20)
        check(p.stat().st_size==size and digest(p)==h,str(target))
        check(not target.exists(),str(target))
        p.rename(target)

def restore(dest,cache,offline=False):
    dest=dest.resolve()
    cache=cache.resolve()
    check(not dest.is_relative_to(cache) and not cache.is_relative_to(dest),'Separate cache and output directories required')
    cache.mkdir(parents=True,exist_ok=True)
    index=fetch('optimizer-dynamics','FILES.csv',cache,INDEX,offline)
    rows=list(csv.DictReader(io.StringIO(index.read_text(encoding='utf-8-sig'))))
    check(len({r['path'] for r in rows})==len(rows)==33023,'File count')
    check({r['release_asset'] for r in rows}==set(VOLUMES),'Asset set')
    total=0
    for asset,(repo,h,n) in sorted(VOLUMES.items()):
        src=fetch(repo,asset,cache,h,offline)
        check(src.stat().st_size==n,asset)
        with zipfile.ZipFile(src) as z:
            for row in rows:
                if row['release_asset']!=asset:
                    continue
                out=safe_target(dest,row['path'])
                want=row['sha256']
                size=int(row['bytes'])
                if out.exists():
                    check(out.is_file() and out.stat().st_size==size and digest(out)==want,'Existing file differs: '+str(out))
                else:
                    with (z.open(row['member']) if row['member'] else src.open('rb')) as data:
                        save_one(out,data,want,size)
                total+=1
        print('verified',total,asset,flush=True)
    check(total==33023,'Count')
    print('All indexed files recovered and verified.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--packages',type=Path,default=Path('verified-downloads'))
    ap.add_argument('--offline',action='store_true')
    args=ap.parse_args()
    restore(args.output,args.packages,args.offline)
