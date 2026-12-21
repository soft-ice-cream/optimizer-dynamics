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
    q=requests.post(base+'/releases',headers=headers,json={'tag_name':target,'target_commitish':os.environ['GITHUB_SHA'],'name':'Verified research archive, 2026-12-21','make_latest':'false','body':'See https://github.com/soft-ice-cream/optimizer-dynamics/tree/main/chat-archive-20261221 for FILES.csv, SHA-256 hashes and restore instructions. Use the attached assets for the snapshot. The automatic source archives are copies of the Git repository.'},timeout=60)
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
    spec={"model-results-001.zip":["73a47af05f97cb2fb34d30ee2d8bac993e6243b99bc0504200caa310eddc0614",118057261],"model-results-002.zip":["19baee20cf059d6fae9f3f62b0f76ec62f43949f42c22bb4faad4907f0e179bb",115026739],"model-results-003.zip":["033d76b6666c7f359c8416dc7bf99ec86bbf53e76b216fb49d35e3bd12e51c2a",65989011],"model-results-004.zip":["febfcfb75ef1c2fb4b7f8696d810938be0c67808f6038179894467245ddd40b8",40421215],"model-results-005.zip":["bc967f93b0340702f960234a32bbd15660228675766232522b4f7a107192d047",42408061],"model-results-006.zip":["7a6f7f8f1af2302b58b04fed2a821b0e037f954290b20b7b2b557b11a9151b93",120120037],"resoss_adaptive.zip":["5474c69fd3e9e0f536a1989a05e7c762f4ca47919d64bf01aada2144e3a5227e",411985089],"resoss_adaptive_risk.zip":["a36a8ca8f1b4b52ce80a36f1e56e9b47a374784792c9845b8a04542ae66c4cc7",366901],"resoss_adaptive_update.zip":["b85687ad9647e20f32e2397c5d3b3175c6d14e66b71006fcd2c7db569e2f209b",1406508],"resoss_analysis.zip":["544ba72787ee7f9449510de54679d2161a166032c17791afdc1992daca0321c6",1875838],"resoss_budget.zip":["542545da5f7c4c9a7f9128a2d55636ea69969acbe6c1e2be5163fedfaf5285b3",59133483],"resoss_direct.zip":["04b7e2cf819f568383c049cffc0291b8675da9e1f352876c78d00d69614dbeef",29966668],"resoss_direction.zip":["79ac503875ab99563a2c86ba9537bac787ba0293adb19c99edd2f53af637ffd9",28001178],"resoss_dual.zip":["d5acd2b45193d8f4658d0230b0bafce01263b49c0aaffc6acd5a365899b37ba4",74550279],"resoss_empirical.zip":["562f5a5d8b39bacb06e42462cf225cb23156a6ac2c8e5d938c1c6c65cf0fe945",10190974],"resoss_joint.zip":["124e9fc2c4ac631220379fef4da79184e9d4fa0967628d7f3ec1b05e42e4c4f9",30759307],"resoss_next.zip":["bde495ebdbc749e002eb9eb6238f755e50fa1a510c8f7f3d4b21d29c7f065d79",21341],"resoss_rederive.zip":["f75ec625abf87e00a49a71880e90025bb32e4d2d7bc3c00efb7e69aff635051d",14574770],"resoss_reliability.zip":["03b8dfd96ad9fdcf0377c752f68bada730a140f358d5bfea43fb73338c07a192",4950116],"resoss_review.zip":["40ef4c30cf294fc75a90bd6d18a6bf6e55fb9479ecbad3f23bd4c73d380483c8",37762],"resoss_risk.zip":["0c403d89861f67c9e75c878ecb03b8c0263c8061a0b1d6ddc2a03351a2f81aed",56589885],"resoss_slow.zip":["f34270de43773a65b85f76eb52539cbbdffd9e64c1372d4716d36541324429e6",480049208],"resoss_v2.zip":["fdd1dd3d8641573707a3ac6a60a7cc047da37e771143b93df5593001055319d7",1572744],"resoss_v3.zip":["6a698ebb45e089d1328194eb91a6e154d11a9703df470843cc94f100d66f44d8",23972222],"state_tracking.zip":["82401045cd1c6cf493530d16f46e0058ec53814582678fa1482cc2bd39f37095",1131739],"stochastic_dynamics_demo.zip":["2e1c27f542e77edc74619096cee837c17c433f8bc5a28c25011c28b610701d8f",595760],"source-full.zip":["6ce5865380c0bf5d7f6a1cf4e9893808cfa37114dab968533efd06e42a80859e",133449236]}
    expected={k:v[0] for k,v in spec.items()}
    rid=create()
    current=ls(rid)
    for name,h in sorted(expected.items(),key=lambda i:(i[0]!='source-full.zip',i[0])):
        if name in current:
            assert current[name]['digest']=='sha256:'+h
            continue


        p=folder/name
        assert p.parent==folder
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
        assert p.stat().st_size==spec[name][1]
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
        publish(rid,p)
        print('VERIFIED',name,flush=True)
        p.unlink()
    after=ls(rid)
    print('published',len(after),'expected in this group',len(expected))

    assert all(s in after and after[s]['digest']=='sha256:'+h for s,h in expected.items())
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
