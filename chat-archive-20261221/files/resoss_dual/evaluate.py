"""Frozen independent calibration. Only the main deployment settings are certified."""
from model import *
from choose import lock
from calibrate import step
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys,time
FOCUS=[*NETS,'difference','retuned']
def names(m):
    return 'base' if m in OLD or m=='difference' else m
def prepare(split):
    lock()
    istest=split.startswith('test')
    if istest:check_scales()
    obs=read('obs_'+split+'_base')
    b0,b,told=obs['b0'],obs['b'],obs['t']
    with np.load(WORK/(split+'.npz')) as f:
        sub=(f['w']-.6*f['a'][:,N:])/.8-b
        p=f['pos'];y=f['y']
    pack={}
    if istest:
        truth=read('truth_'+split)
        clean=truth['clean']
        pack.update(pos=p,cut=truth['cut'],mirror=truth['mirror'],legacy_t=told,
                    base=((y-b)**2).mean(1),clean_base=((clean-b)**2).mean(1),
                    legacy_base=((y-b0)**2).mean(1),legacy_clean=((clean-b0)**2).mean(1))
    for m,c in settings().items():
        ref=b0 if m=='legacy' else b
        if m=='difference':u=sub
        elif m in OLD:u=obs['u']
        else:
            tag='obs_'+split+'_'+m
            if '--watch' in sys.argv:
                clock=time.time()
                while not (WORK/(tag+'.npz')).exists():
                    if time.time()-clock>1800:raise TimeoutError(tag)
                    time.sleep(2)
                time.sleep(.15)
            u=read(tag)['u']
        t=told if m in ('legacy','oldgate') else threshold_times(u,c['threshold'])
        def values(start,k):
            d=direction(ref,u,start,k)
            assert np.max((d*d).mean(1))<=.25+1.e-10
            assert np.max(np.maximum(0,d*(2*ref+d)).mean(1))<=.4+1.e-10
            a=(d*d).mean(1);r=((y-ref)*d).mean(1)
            assert np.all(a[start>=H]==0.)
            if not istest:return np.column_stack((a,r))
            return np.column_stack((a,r,start,((clean-ref)*d).mean(1),(d!=0.).sum(1)))
        pack[m]=values(t,c['gain'])
        if istest and m in FOCUS:pack['common_'+m]=values(told,.50)
    np.savez_compressed(OUT/f'{split}.npz',**pack)
    print('computed',split,flush=True)
def calibrate(verbose=False):
    lock()
    cal=[dict(np.load(OUT/f'cal{i}.npz')) for i in (0,1)]
    coeff={'legacy':.254};rows=[]
    for m in settings():
        if m=='legacy':continue
        vals=[d[m] for d in cal]
        assert all(v.shape==(65536,2) and np.isfinite(v).all() for v in vals)
        g=0.
        for j in range(1,1001):
            q=[dict(name=m,domain=i,**step(j/1000,v)) for i,v in enumerate(vals)]
            rows+=q
            if not all(r['accepted'] for r in q):break
            g=j/1000
        coeff[m]=g
        if verbose:print(m,g,[(r['domain'],r['pass_freq'],r['pass_tail']) for r in q if not r['accepted']],flush=True)
    return coeff,rows
def seal():
    return {name:sha256((OUT/name).read_bytes()).hexdigest() for name in ['cal0.npz','cal1.npz','lock.json','scales.json','steps.csv']}
def check_scales():
    assert json.loads((OUT/'calibration_lock.json').read_text())==seal()
if __name__=='__main__':
    run=sys.argv[1]
    if run not in ('all','cal','test'):raise ValueError(run)
    if '--watch' in sys.argv:
        start=time.time()
        while not (OUT/'lock.json').exists():
            if time.time()-start>1800:raise TimeoutError('model lock')
            time.sleep(2)
    if run!='test':
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(prepare,['cal0','cal1']))
        coeff,rows=calibrate(True)
        write('steps',rows)
        (OUT/'scales.json').write_text(json.dumps(coeff,indent=2))
        (OUT/'calibration_lock.json').write_text(json.dumps(seal(),indent=2))
    if run!='cal':
        with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(prepare,['test0','test1','test2']))
