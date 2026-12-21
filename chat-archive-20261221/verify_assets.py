"""Reassemble verified archive assets on GitHub. No user files are removed."""
import os, hashlib, time, sys, json, gzip, csv, zipfile, io, tempfile
from pathlib import Path, PurePosixPath
import requests

repo='soft-ice-cream/optimizer-dynamics'
assert os.environ['GITHUB_REPOSITORY']==repo
base='https://api.github.com/repos/'+repo
src=490733882
target='research-snapshot-20261221'
headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'User-Agent':'verify-research-archive'}
def get(uri,**kwargs):
    for attempt in range(6):
        try:
            response=requests.get(base+uri,headers={**headers,**kwargs},timeout=150)
            response.raise_for_status()
            return response
        except requests.RequestException:
            time.sleep(4+attempt*4)
    raise RuntimeError(uri)
def ls(rid):
    files={}
    for page in range(1,12):
        rows=get('/releases/'+str(rid)+'/assets?per_page=100&page='+str(page)).json()
        for v in rows:
            if v['state']=='uploaded':files[v['name']]=v
        if len(rows)<100:break
    return files
def body(a):
    x=get('/releases/assets/'+str(a['id']),Accept='application/octet-stream').content
    assert 'sha256:'+hashlib.sha256(x).hexdigest()==a['digest'] and len(x)==a['size']
    return x
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def create():
    prev=get('/releases?per_page=100').json()
    found=[r for r in prev if r['tag_name']==target]
    if found:return found[0]['id']
    q=requests.post(base+'/releases',headers=headers,json={'tag_name':target,'target_commitish':os.environ['GITHUB_SHA'],'name':'Verified research archive, 2026-12-21','make_latest':'false','body':'Download FILES.csv and SHA256SUMS.txt for the per-file index and archive checksums. Use the attached assets for the snapshot. The automatic source archives are copies of the Git repository.'},timeout=60)
    q.raise_for_status()
    return q.json()['id']

def publish(rid,p):
    h=digest(p)
    for attempt in range(4):
        try:
            with p.open('rb') as data:
                r=requests.post('https://uploads.github.com/repos/'+repo+'/releases/'+str(rid)+'/assets',params={'name':p.name},headers={**headers,'Content-Type':'application/octet-stream'},data=data,timeout=480)
            if r.status_code==201 and r.json()['digest']=='sha256:'+h:return
        except requests.RequestException:pass
        time.sleep(8)
        prev=ls(rid).get(p.name)
        if prev:
            assert prev['digest']=='sha256:'+h
            return
    raise RuntimeError(p.name)

def run(folder):
    incoming=ls(src)
    checks=body(incoming['SHA256SUMS.txt'])
    assert hashlib.sha256(checks).hexdigest()=='662c84a2b1f9c93f4ef1717fb5723b6cbe135ef8de5542bc8da318bd84b2a32f'
    raw=gzip.decompress(body(incoming['FILES.csv.gz']))
    assert hashlib.sha256(raw).hexdigest()=='18f7df31acf3aa8e6a1db9845788dfd09e82ef14e3dcadb54f0eea34280ac194'
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    expected={row.split()[1]:row.split()[0] for row in checks.decode().splitlines()}
    assert len(rows)==33023 and len(expected)==57
    rid=create()
    current=ls(rid)
    for name,b in [('FILES.csv',raw),('SHA256SUMS.txt',checks)]:
        p=folder/name
        p.write_bytes(b)
        if name not in current:publish(rid,p)
        else:assert current[name]['digest']=='sha256:'+digest(p)
    for name,h in sorted(expected.items(),key=lambda i:(i[0]!='source-full.zip',i[0])):
        if name in current:
            assert current[name]['digest']=='sha256:'+h
            continue

        if os.environ.get('PHASE')=='early' and name!='source-full.zip' and name not in incoming and (name.startswith('model-results-') or name in ('resoss_adaptive.zip','resoss_slow.zip','resoss_adaptive_evidence.zip')):continue
        selected=[r for r in rows if r['release_asset']==name]
        p=folder/name
        assert p.parent==folder and selected
        with p.open('wb') as f:
            if name in incoming:
                a=incoming[name]
                assert a['digest']=='sha256:'+h
                with get('/releases/assets/'+str(a['id']),Accept='application/octet-stream') as r:
                    for b in r.iter_content(1024*1024):f.write(b)
            else:
                for i in range(1,250):
                    k=name+'.part%03d'%i
                    a=next((incoming[k+suffix] for suffix in ('','.retry','.r02','.r03','.r04') if k+suffix in incoming),None)
                    if not a:break
                    f.write(body(a))
        if digest(p)!=h:
            print('INCOMPLETE',name,flush=True)
            continue
        with zipfile.ZipFile(p) as z:
            for row in selected:
                if row['member']:
                    assert z.getinfo(row['member']).file_size==int(row['bytes'])
                    with z.open(row['member']) as fp:
                        assert hashlib.file_digest(fp,'sha256').hexdigest()==row['sha256']
                else:assert h==row['sha256'] and p.stat().st_size==int(row['bytes'])
        publish(rid,p)
        print('VERIFIED',name,len(selected),flush=True)
        p.unlink()
    after=ls(rid)
    print('published',len(after),'of 59')
    if os.environ.get('PHASE')=='early':return
    assert all(s in after and after[s]['digest']=='sha256:'+h for s,h in expected.items())
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
