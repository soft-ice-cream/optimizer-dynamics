"""Generate the frozen finite-control experiment. Run with the default Python."""
from common import np,os,sys,HERE,ROOT,Path,time,json,record,save
import subprocess
from threadpoolctl import threadpool_limits
import numba
import window_fast as wf
import sensor_score as ss

CASES=(('half',.06,.5,128),('full',.06,1.,16),('short',.015,1.,128))
BANK=ROOT/'reference_scores'
SIZE=4096
PYTHON=Path.home()/'.conda'/'envs'/'laplace01'/'python.exe'

def spec(i,j):
    if i==3:
        if j not in (0,1,2):raise ValueError('Unknown follow-up bank')
        groups=16384;length=64 if j==2 else 16
        seeds=1127000000+300000*j+1000*np.arange(groups*length//SIZE)
        return BANK/f'audit_full_{j}.npz',.06,1.,groups,length,seeds
    name,eps,lam,n=CASES[i]
    groups=2048 if j<4 else 1024
    length=n*(4 if j in (2,6) else 1)
    blocks=groups*length//SIZE
    assert blocks*SIZE==groups*length and 0<blocks<500
    seeds=1100000000+8000000*i+500000*j+1000*np.arange(blocks)
    return BANK/f'{name}_{j}.npz',eps,lam,groups,length,seeds

def load(i,j):
    file,eps,lam,groups,length,seeds=spec(i,j)
    with np.load(file,allow_pickle=False) as z:
        assert (z['seeds']==seeds).all() and tuple(z['params'])==(i,j,eps,lam)
        v=z['scores']
        assert v.shape==(groups,length,2) and np.isfinite(v).all()
        return v

def fill(p,i,j):
    file,eps,lam,groups,length,seeds=spec(i,j)
    if file.exists():
        load(i,j)
        return
    t0=time.perf_counter()
    score=np.empty((groups*length,2))
    print(file.name,len(score),flush=True)
    for b,seed in enumerate(seeds):
        message=[SIZE,int(seed),eps,lam,j>=4,j in (1,5)]
        p.stdin.write((json.dumps(message)+'\n').encode('ascii'))
        p.stdin.flush()
        buf=p.stdout.read(SIZE*192*8)
        if len(buf)!=SIZE*192*8:raise RuntimeError(f'Short pipe read {len(buf)} at {message}')
        raw=np.frombuffer(buf,dtype='<f8').reshape(SIZE,12,16).copy()
        v=score[SIZE*b:SIZE*(b+1)]
        v[:,0]=wf.predict_compiled(raw,eps,lam)
        v[:,1]=ss.projected(ss.components(raw@ss.sa.BASIS,eps),eps,lam)[0]
        assert np.isfinite(v).all()
        if not b:
            e=np.max(np.abs(v[:32,0]-wf.as_score(wf.reference(raw[:32],eps),lam)))
            assert e<1.e-8,e
        if (b+1)%32==0 or b+1==len(seeds):
            print(f'    {b+1}/{len(seeds)} {time.perf_counter()-t0:.1f}s',flush=True)
    tmp=file.with_suffix('.partial.npz')
    np.savez(tmp,scores=score.reshape(groups,length,2),seeds=seeds,params=[i,j,eps,lam],err=e)
    tmp.replace(file)

def main():
    BANK.mkdir(exist_ok=True)
    numba.set_num_threads(1)
    t=time.perf_counter()
    p=subprocess.Popen([str(PYTHON),'-X','utf8','-B','-u',str(HERE/'reference_draw.py')],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=HERE,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    try:
        with threadpool_limits(limits=1):
            for i in range(len(CASES)):
                for j in range(7):fill(p,i,j)
    finally:
        p.stdin.close()
        p.stdout.close()
        if p.wait():raise RuntimeError('Physical generator failed')
    rows=[];seeds_all=[];total=0
    for i,(name,eps,lam,n) in enumerate(CASES):
        for j in range(7):
            file,*_,seeds=spec(i,j)
            seeds_all.extend(seeds)
            with np.load(file,allow_pickle=False) as z:err=float(z['err'])
            v=load(i,j).reshape(-1,2)
            total+=len(v)
            for c,key in enumerate(('new','old')):
                x=v[:,c]
                rows.append(dict(case=name,bank=j,method=key,N=len(x),eps=eps,lam=lam,
                    seed0=seeds[0],seed_last=seeds[-1],maxerr32=err,mean=x.mean(),
                    std=x.std(ddof=1),q05=np.quantile(x,.05),q95=np.quantile(x,.95)))
    assert total==5570560 and min(np.diff(sorted(seeds_all)))>=1000
    save('reference_banks',rows)
    print('Records',total,'wall',time.perf_counter()-t,flush=True)

if __name__=='__main__':main()
