"""Frozen finite-variance prediction and predeclared numerical repeats. No labels."""
from rotorx_path_adapt import *
from rotorx_prior_data import active_rows,get as prior_inputs
from rotorx_tangent_data import observations
import rotorx_rate_pre as rate
SETTINGS={'brown':('brown',1.,'rate',0),'white':('jitter',1.,'white_rate',0),
          'split':('brown',0.,'split',32)}
SCENES=('d10','d30','d05','d15','d25','d20','rotor','tail','far')
EXTRA_SEED=2300848100
def jobs(tags):
    for names in (('d10','d30'),('d05','d15','d25'),('d20','rotor','tail','far')):
        for m in (2,3,4):
            for tag in names:
                if tag in tags:yield tag,m
def file(method,tag,m,j):return CACHE/f'path_{method}_{tag}_{m}_{j}.npz'
def rates(method):
    key=SETTINGS[method][2]
    x=read('prior_train')
    return {int(row['fold']):float(row['q'])for row in x if row['method']==key}
def additional(d):
    i=np.array([int(s.rsplit('_',1)[1])for s in d['note']])
    choose=(i%10==5)&(d['sensor']==((i//10)%4))
    assert choose.sum()*40==len(i)
    return choose
def blank(n):
    return dict(mean=np.full(n,np.nan+1j*np.nan),bound=np.zeros(n),diversity=np.ones(n),
       peak=np.zeros(n),distance=np.zeros(n),gradient=np.zeros(n),steps=np.zeros(n,dtype=int),
       smallest=np.ones(n),count=np.zeros(n,dtype=int))
def calculate(method,tag,m,j,d,fold,h,r,refine,base,extra):
    start=time.perf_counter()
    kind,c,key,half=SETTINGS[method]
    delta=rate.DURATION.get(tag,.2)
    coef=rates(method)
    gap=rate.GRIDS[tag][j]
    z=blank(len(fold));repeat=blank(len(fold))
    seen=np.zeros(len(fold),int)
    for f in np.unique(fold):
        q=coef[f]*delta/.2
        sel=fold==f
        if q==0.:
            z['mean'][sel]=base[sel]
            repeat['mean'][sel]=base[sel]
            seen[sel]+=1
            continue
        for N,idx in [(4096,sel&~refine),(8192,sel&refine)]:
            if not idx.any():continue
            a=adapted(h[idx],r[idx],m,gap,q,step=delta,fold=fold[idx],kind=kind,c=c,
                      half=half,N=N,tolerance=1.e-6)
            for k in z:z[k][idx]=a[k]
            seen[idx]+=1
        idx=extra&sel
        b=adapted(h[idx],r[idx],m,gap,q,step=delta,fold=fold[idx],kind=kind,c=c,
                  half=512,seed=EXTRA_SEED,N=8192,tolerance=1.e-8,inflate=1.12)
        for k in repeat:repeat[k][idx]=b[k]
    assert np.all(seen==1)
    assert all(np.isfinite(v).all()for v in z.values())
    assert all(np.isfinite(v[extra]).all()for v in repeat.values())
    assert np.max(abs(z['mean']))<1.00001 and z['bound'].max()<=1.001e-6
    archive(file(method,tag,m,j),dict(**z,extra=extra,second=repeat['mean'][extra],quality=repeat['diversity'][extra],
       sensor=d['sensor'],note=d['note'],fold=fold,
       elapsed=time.perf_counter()-start),True)
    print(method,tag,m,j,round(time.perf_counter()-start,1),'rms',
          round(np.sqrt(np.mean(abs(z['mean'][extra]-repeat['mean'][extra])**2)),6),
          'low',round(z['diversity'].min(),4),'grad',round(z['gradient'].max(),4),flush=True)
def run(method,tags):
    assert method in SETTINGS and set(tags)<=set(SCENES)
    for tag,m in jobs(tags):
        d,fold=active_rows(tag,m)
        with np.load(rate.path(tag,m),allow_pickle=False)as z:refine=z['refine']
        extra=additional(d)
        base=prior_inputs(tag,m)['base']
        for j in range(len(rate.GRIDS[tag])):
            if file(method,tag,m,j).exists():continue
            h,r=observations(tag,m,j,d)
            calculate(method,tag,m,j,d,fold,h,r,refine[:,j],base[:,j],extra)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:]or SCENES)
