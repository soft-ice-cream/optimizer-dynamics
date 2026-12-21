"""Optional. Fetch public CC BY 4.0 sources from the original repositories with bounded writes."""
from pathlib import Path
import argparse, hashlib, time, sys
import requests
HERE=Path(__file__).resolve().parent
ROOT=HERE/'work'/'downloads'
NS="https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth/nsynth-"
SOL="https://zenodo.org/records/3685367/files/"
FILES={
 'train':(NS+"train.jsonwav.tar.gz","train.part",0,140000000,None),
 'more':(NS+"train.jsonwav.tar.gz","train-extra.part",140000000,2000000000,None),
 'valid':(NS+"valid.jsonwav.tar.gz","nsynth-valid.tar.gz",0,1068767009,"87e94a00a19b6dbc99cf6d4c0c0cae87"),
 'csv':(SOL+"TinySOL_metadata.csv?download=1","TinySOL_metadata.csv",0,400000,"a86c9bb115f69e61f2f25872e397fc4a"),
 'sol':(SOL+"TinySOL.tar.gz?download=1","TinySOL.tar.gz",0,1100000000,"36030a7fe389da86c3419e5ee48e3b7f"),
}
def digest(file,alg='md5'):
    with file.open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def fetch(key):
    url,fname,start,limit,exact=FILES[key]
    file=ROOT/fname
    if file.exists():
        if (exact and digest(file)==exact) or (not exact and file.stat().st_size==limit):
            print(fname,'already present',flush=True);return
        raise ValueError('Please preserve incomplete or unverified existing file in another location first: '+fname)
    tmp=file.with_name(fname+'.partial')
    for k in range(6):
        skip=tmp.stat().st_size if tmp.exists() else 0
        if skip==limit or (exact and skip and digest(tmp)==exact):break
        headers={'Accept-Encoding':'identity','User-Agent':'ResOSS-AcademicResearch/1.0'}
        if skip or key in ('train','more'):headers['Range']=f'bytes={start+skip}-{start+limit-1}'
        try:
            with requests.get(url,stream=True,timeout=(15,120),headers=headers) as r:
                r.raise_for_status()
                if 'Range' in headers and (r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start+skip}-')):
                    raise ValueError('Expected the requested byte range')
                if int(r.headers.get('Content-Length','0'))+skip>limit:raise ValueError('File too large')
                print('reading',fname,r.status_code,r.headers.get('Content-Length'),skip,flush=True)
                with tmp.open('ab') as f:
                    for block in r.iter_content(1024*512):
                        if f.tell()+len(block)>limit:raise ValueError('unexpected data')
                        f.write(block)
                        if f.tell()//50000000!=(f.tell()-len(block))//50000000:print(fname,f.tell(),flush=True)
            if exact and digest(tmp)==exact:break
        except requests.RequestException as e:
            print(e,flush=True)
            if k==5:raise
            time.sleep(min(2**k,15))
    if exact:assert digest(tmp)==exact
    else:assert tmp.stat().st_size==limit
    assert not file.exists()
    tmp.rename(file)
    print(file.name,file.stat().st_size,digest(file,'sha256'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('keys',choices=list(FILES),nargs='+')
    args=p.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    for key in args.keys:fetch(key)
