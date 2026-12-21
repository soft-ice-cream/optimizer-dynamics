"""Second round with different calibration and test streams. Never tune from these files."""
from vpolicy import *
from calibrate import step,lock,sha256
def vlock():
    lock()
    for name,q in json.loads((OUT/'vlock.json').read_text()).items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=q:raise ValueError(name+' was changed')
def collect(name):
    vlock()
    is_test=name.startswith('vtest')
    names=list(vcfg())
    if is_test:assert set(vscales())==set(names)
    o=read('obs_'+name)
    b,u=o['b'],o['u']
    with np.load(WORK/f'{name}.npz') as f:a,h,p=f['a'],f['pre'],f['pos']
    n=len(p)
    dec=np.empty((len(names),3,n))
    for j in range(0,n,512):
        r=slice(j,j+512)
        z=decision_features(a[r],h[r],p[r],b[r],u[r])
        for ix,m in enumerate(names):dec[ix,:,r]=va(a[r],h[r],p[r],b[r],u[r],m,z)
    with np.load(WORK/f'{name}.npz') as f:y=f['y']
    pack={}
    if is_test:
        truth=read('vtruth'+name[-1])
        clean=truth['clean']
        pack.update(base=((y-b)**2).mean(1),clean_base=((clean-b)**2).mean(1),
                    pos=p,cut=truth['cut'],mirror=truth['mirror'])
    for m,(t,s,k) in zip(names,dec):
        d=rollout(b,u*k[:,None],t,s)
        assert np.max((d*d).mean(1))<=.25+1e-10
        assert np.max(np.maximum(d*(d+2*b),0).mean(1))<=.4+1e-10
        ab=np.column_stack(((d*d).mean(1),((y-b)*d).mean(1)))
        if not is_test:pack[m]=ab;continue
        def wrong(g):return (d*(g*d-2*(y-b))>0.).sum(1) if g>0 else np.zeros(n)
        pack[m]=np.column_stack((ab,t,s,((clean-b)*d).mean(1),(d!=0.).sum(1),
                                wrong(vscales()[m]['gamma']),wrong(vcfg()[m]['cap'])))
        pack['k_'+m]=k
    np.savez_compressed(OUT/f'{name}.npz',**pack)
    print('saved',name,flush=True)
def calibrate(verbose=True):
    vlock()
    cal=[dict(np.load(OUT/f'vcal{j}.npz')) for j in (0,1)]
    params={};rows=[]
    for m,c in vcfg().items():
        if m=='legacy':
            params[m]=dict(gamma=.207,status='previous')
            continue
        v=[d[m] for d in cal]
        assert all(x.shape==(65536,2) and np.isfinite(x).all() and x[:,0].max()<=.25+1.e-10 for x in v)
        g=0.
        for j in range(1,round(1000*c['cap'])+1):
            r=[dict(method=m,domain=i,**step(j/1000.,x)) for i,x in enumerate(v)]
            rows.extend(r)
            if not all(a['accepted'] for a in r):break
            g=j/1000.
        fail=[str(q['domain'])+'/'+kind for q in r for kind in ('freq','tail') if not q['pass_'+kind]]
        params[m]=dict(gamma=g,status='pass' if g else 'no_update',stop=fail)
        if verbose:print(m,g,fail,flush=True)
    return params,rows
def score_all():
    from score import run
    return run(vcfg(),vscales(),'v273',[x for x in vcfg() if x!='v273'],'v')
if __name__=='__main__':
    import sys
    mode=sys.argv[1]
    if mode=='cal':
        for j in range(2):collect(f'vcal{j}')
        s,t=calibrate()
        (OUT/'vcalibrated.json').write_text(json.dumps(s,indent=2))
        write('vsteps',t)
    elif mode=='test':
        for j in range(2):collect(f'vtest{j}')
        score_all()
    elif mode=='score':score_all()
    else:raise ValueError('cal, test or score')
