"""Optional bounded byte-range retriever for NSynth if a server times out on large responses."""
import argparse,sys,os,time,re,subprocess
from concurrent.futures import ThreadPoolExecutor
from get_audio import ROOT,FILES,digest
CHUNK=16000000
def block(entry):
    key,j=entry
    url,filename,offset,n,md5=FILES[key]
    assert key in {'valid','more','train'}
    if (ROOT/filename).exists() and (ROOT/filename).stat().st_size==n:return None
    directory=ROOT/key
    path=directory/f'{j:04d}.part'
    lo=j*CHUNK
    hi=min(n,(j+1)*CHUNK)
    count=hi-lo
    if path.is_file() and path.stat().st_size==count:return path
    if path.is_file():raise ValueError(path)
    need=f'{lo+offset}-{hi+offset-1}'
    stage=directory/f'{j:04d}.tmp'
    for k in range(4):
        cmd=['curl.exe' if os.name=='nt' else 'curl','-fsS','--location','--connect-timeout','20',
            '--max-time','160','--range',need,'--max-filesize',str(count),
            '--dump-header','-','--output',str(stage),url]
        resp=subprocess.run(cmd,capture_output=True,text=True)
        header=resp.stdout.lower()
        if (resp.returncode==0 and f'content-range: bytes {need}/' in header
                and stage.stat().st_size==count):
            stage.rename(path)
            print(key,j,'ok',hi,flush=True);return path
        print(key,j,resp.returncode,resp.stderr[-120:],flush=True)
        if k<3:time.sleep(3*(k+1))
    raise ValueError(f'Failed {key} part {j}')
def fetch(key,end,jobs):
    _,filename,_,n,md5=FILES[key]
    (ROOT/key).mkdir(exist_ok=True,parents=True)
    size=(n+CHUNK-1)//CHUNK
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        parts=list(pool.map(block,[(key,j) for j in range(min(size,end))]))
    if None in parts or end<size:return
    if md5:
        import hashlib
        h=hashlib.md5()
        for path in parts:h.update(path.read_bytes())
        assert h.hexdigest()==md5
    print('success',key,len(parts),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('keys',nargs='+',choices=['valid','train','more'])
    ap.add_argument('--jobs',type=int,choices=[1,2,3,4],default=3)
    ap.add_argument('--end',type=int,default=1000)
    args=ap.parse_args()
    for key in args.keys:fetch(key,args.end,args.jobs)
