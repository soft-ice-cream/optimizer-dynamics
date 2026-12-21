"""Independent fixed-trigger counterfactual records and separate calibration."""
from starts import *
from freeze import METHODS, check
from calibrate import step
import history_control
import sys
from concurrent.futures import ProcessPoolExecutor
EXTRA=['old','mse273','tail273','angle273','both273']
def collect(split):
    check()
    istest=split.startswith('test')
    if istest:assert (OUT/'scales.json').is_file()
    z=read('gate_'+split)
    with np.load(WORK/f'{split}.npz') as f:a,h,p=f['a'],f['pre'],f['pos']
    b=z['b']
    if istest:pooled,bypos=history_control.predict(a[:,:N],h,p)
    with np.load(WORK/f'{split}.npz') as f:y=f['y']
    n=len(p)
    saved={}
    if istest:
        truth=read('truth'+split[-1])
        saved.update(pos=p,base=np.mean((y-b)**2,1),pooled=np.mean((y-pooled)**2,1),
              bypos=np.mean((y-bypos)**2,1),mirror=truth['mirror'],cut=truth['cut'],
              clean_base=np.mean((truth['clean']-b)**2,1))
        for r in RULES:saved[r]=z[r]
    for m in METHODS:
        rules=list(RULES) if istest and m in EXTRA else ['main']
        ids=np.flatnonzero(np.minimum.reduce([z[r] for r in rules])<H)
        if m=='old':v=z['u'][ids]
        else:
            v=np.empty((len(ids),H))
            for j in range(0,len(ids),128):
                ii=ids[j:j+128]
                v[j:j+128]=raw(a[ii],h[ii],p[ii],[m])[1][:,0]
        for r in rules:
            gain,g=RULES[r]
            t=z[r][ids]
            dr=move(b[ids],v,t,gain)
            assert np.all(np.maximum(0,dr*(2*b[ids]+dr)).mean(1)<.40+1e-10)
            A,B=stats(dr,y[ids]-b[ids])
            assert np.all(A<=.25+1e-10) and (A[t>=H]==0).all()
            if not istest:
                vals=np.zeros((n,2));vals[ids]=np.column_stack([A,B]);saved[m]=vals
            else:
                vals=np.zeros((n,5))
                vals[ids]=np.column_stack([A,B,((y[ids]-pooled[ids])*dr).mean(1),
                       ((truth['clean'][ids]-b[ids])*dr).mean(1),(dr!=0.).sum(1)])
                saved[r+'__'+m]=vals
    np.savez_compressed(OUT/f'{split}.npz',**saved)
    print('computed',split,flush=True)
def calibrate():
    check()
    cal=[dict(np.load(OUT/f'cal{j}.npz')) for j in range(2)]
    scales={}; rows=[]
    for m in METHODS:
        assert all(x[m].shape==(65536,2) and np.isfinite(x[m]).all() for x in cal)
        g=0.
        for j in range(1,1001):
            details=[dict(name=m,domain=i,**step(j/1000.,x[m])) for i,x in enumerate(cal)]
            rows.extend(details)
            if not all(item['accepted'] for item in details):break
            g=j/1000.
        scales[m]=g
    return scales,rows
if __name__=='__main__':
    mode=sys.argv[1]
    if mode not in ('cal','test'):raise ValueError(mode)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect,[mode+str(j) for j in range(2 if mode=='cal' else 3)]))
    if mode=='cal':
        d,t=calibrate()
        print(d,flush=True)
        write('steps',t)
        (OUT/'scales.json').write_text(json.dumps(d,indent=2))
