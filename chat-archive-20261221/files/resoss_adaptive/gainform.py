"""Independent retest of detuning control in the partially observed setting."""
from gainlearn_fit import *
from gainlearn_data import features,draws,AMP,equation,CAND,K
from gainlocal_integral import posterior
from duo_net import metrics
KW=dict(phase_passes=2,dephase=1.)
R=20
CASES=[(m,r)for r in range(R)for m in (1,2,3)]
MODELS=['light','heat','naive','rb','hard','teacher','full']
CHOICES={f'{name}{n}':Config(n=n,target=name,steps=192 if n==8192 else 128)
             for n in (2048,4096,8192)for name in (MODELS if n!=8192 else ['rb','hard'])}
def seed(m,r):return 3850000000+1000000*m+30000*r
def rawfile(m,r):return ROOT/'gainform_cache'/f'data_{m}_{r:02d}.npz'
def weights(m,r):return ROOT/'gainform_models'/f'model_{m}_{r:02d}.npz'
def scfile(m,r):return ROOT/'gainform_scores'/f'scores_{m}_{r:02d}.npz'
def build(s,m,train):
    from gain_detune import raw
    from gain_deltacv import fit as control,loglaw,correction
    from duo_physics import labels
    from duo_moments import raw_integral
    u={}
    for j in range(32):
        a=s+j
        d=draws(256,K,m,a)
        t=np.random.default_rng(a+1000).uniform(-AMP,AMP,(256,2))
        y,r=labels(d,m,t,fast=True)
        block=features(y,m,**KW)
        if train:
            block.update(hard=poly(t/AMP),rb=raw_integral(t,r['path'],r['energy']))
            if j<16:
                y1,g=raw(d,m,t)
                assert abs(y-y1).max()<1.e-9
                B,M=control(loglaw(g))
                block.update(light=g['light'],full=g['light']+correction(g,B),
                      heat=g['light']+correction(g,B,'heat'),naive=g['light']+correction(g,B,feedback=0.),
                      teacher=posterior(equation(y,m,**CAND['dense'],**KW))[:,4:9])
        else:
            block.update(t=t,obs=y)
            for tag in ('dense','medium'):
                z=equation(y,m,**CAND[tag],**KW)
                v=posterior(z,t)[:,:4]
                block['ref_'+tag]=v
                idx=np.unique(np.r_[np.arange(2),np.max(np.abs(z[:,:,3:6]),axis=(1,2)).argmax()])
                block['check_'+tag]=abs(v[idx]-posterior(z[idx],t[idx],n=40,refine=2.)[:,:4]).max(0,keepdims=True)
            block['ref_prior']=posterior(block['z'],t)[:,:4]
        for k,v in block.items():u.setdefault(k,[]).append(v)
    out={k:np.concatenate(v)for k,v in u.items()}
    assert all(np.isfinite(v).all() for v in out.values())
    return out
def generate(m,r):
    if rawfile(m,r).exists():return
    s=seed(m,r);z=time.perf_counter()
    a=build(s,m,True);q=time.perf_counter()
    print(m,r,'training paths',round(q-z,2),flush=True)
    b=build(s+10000,m,False)
    test=time.perf_counter()-q
    dump(rawfile(m,r),dict(seed=s,train=a,test=b,prep=q-z,hold=test))
def train_one(m,r,device='cpu'):
    if weights(m,r).exists():return
    v=load(rawfile(m,r));s=seed(m,r)
    assert int(v['seed'])==s
    a=v['train']
    cache={};w={}
    for k,c in CHOICES.items():
        if c.n not in cache:cache[c.n]=setup(a,c)
        w[k]=fit(a,c,s+7000,device,cache[c.n])
    dump(weights(m,r),w)
def score(m,r):
    if scfile(m,r).exists():return
    h=load(rawfile(m,r))
    s=seed(m,r)
    assert int(h['seed'])==s
    b=h['test'];v=load(weights(m,r));t=b['t']
    x=choose(b,len(t))
    f=features(b['obs'][:256],m,**KW)
    assert max(abs(x[k][:256]-v0).max() for k,v0 in f.items())<1.e-8
    z=x['z']
    ix=np.argsort(abs(z[:,:,3:6]).max((1,2)))[-8:]
    idx=np.unique(np.r_[np.arange(64),ix])
    rows=[];a=[]
    for key in ['prior','medium','dense',*CHOICES]:
        if key in CHOICES:
            w=v[key]
            assert int(w['seed'])==s+7000 and int(w['n'])==CHOICES[key].n
            shift=output(x,w)
            q=posterior(z,t,shift)[:,:4]
            err=abs(q[idx]-posterior(z[idx],t[idx],shift[idx],n=40,refine=2.)[:,:4]).max(0)
            exp=float(w['export'])
        else:
            q=b['ref_'+key]
            if key=='prior':
                err=abs(q[idx]-posterior(z[idx],t[idx],n=40,refine=2.)[:,:4]).max(0)
            else:err=b['check_'+key].max(0)
            exp=0.
        a.append(q)
        rows.append(dict(m=m,r=r,s=s,key=key,**metrics(q,t),n=len(q),numeric=err.max(),
                log_numeric=err[0],export=exp,prep=float(h['prep']),test=float(h['hold'])))
    save(f'gainform_test_{m}_{r:02d}',rows)
    scores=np.stack(a,1)
    dump(scfile(m,r),dict(seed=s,keys=np.array([a['key']for a in rows]),
         gains=scores[:,:,0].reshape(64,-1,len(rows)).mean(1),t=t,
         prediction=scores[:,:,1:].astype(np.float32),gap=(scores[:,:,0]-scores[:,:1,0]).astype(np.float32)))
def run(kind,start=0,end=60,worker=0,total=1,device='cpu'):
    if kind=='train':
        import torch
        torch.set_num_threads(1)
    tic=time.perf_counter()
    for j,(m,r)in enumerate(CASES):
        if not (start<=j<end and j%total==worker):continue
        if kind=='data':generate(m,r)
        if kind=='train' and rawfile(m,r).exists():train_one(m,r,device)
        if kind=='test' and weights(m,r).exists():score(m,r)
        print(kind,j,m,r,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:6]),*sys.argv[6:])
