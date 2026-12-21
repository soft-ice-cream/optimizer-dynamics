"""Pooled, fixed-study controls around a pilot selected physical prior."""
from gate_residual import *
RESMAIN='adaptive'
RESCONTROL=['plain','unit','constant','anti','full','physical_full','shift','affine','original','pilot','micro','first']
def adapt_path(r):return ROOT/'gateadapt_models'/f'adapt_{r:02d}.npz'
def adaptseed(r):return 4050000000+40000*r
def configs(n):
    C=8./9.
    reg=.1 if n==512 else .01
    step=60 if n==512 else 300
    items=[Model('adaptive','fade_slow',reg=reg,coeff=C),Model('plain','plain',reg=reg),
       Model('unit','slow',reg=reg),Model('constant','slow',reg=reg,coeff=C),Model('anti','anti',reg=reg),
       Model('full','fade_full',reg=reg,coeff=C),Model('physical_full','fade_full',physical=True,reg=reg,coeff=C)]
    configs=[(step,items)]
    selection={q['name']:q for q in table('gateres_selection') if int(q['n'])==n}
    for name,kind in [('fixed','constant'),('affine','shape')]:
        v=selection[name]
        c=Model('shift'if name=='fixed'else name,'fade_slow',kind,'linear',coeff=C,reg=float(v['reg']))
        configs.append((int(v['steps']),[c]))
    return configs
def fit_adapt(r,device='cuda'):
    path=adapt_path(r)
    if path.exists():return
    b=pooled_data(r)
    s=adaptseed(r)
    output=dict(seed=s,source=np.array([source(k,r)for k in GROUPS]))
    for n in SIZES:
        start=time.perf_counter()
        for st,group in configs(n):
            j,m=next(train(b,n,group,s,points=[st],device=device))
            assert j==st and len(m)==len(group)
            for name,p in zip(group,m):
                output[tag(n,name.name)]=p
        output[tag(n,'time')]=time.perf_counter()-start
    dump(path,output)

def compare_adapt(b,n,q,p):
    v=b['local']
    vals={'pilot':physics_log(v,physics_prior(b['X'])),
          'micro':physics_log(v,physics_prior(b['Xphysical'])),
          'first':v[:,0],'original':predict(b,q[tag(n,TARGET)])}
    names=[RESMAIN]+RESCONTROL
    for name in names:
        if name not in vals:vals[name]=observed(b,p[tag(n,name)])
    assert sorted(vals)==sorted(names)
    return names,np.column_stack([vals[k]for k in names])

def verify():
    v=[]
    for r in range(20):
        p=load(adapt_path(r))
        assert int(p['seed'])==adaptseed(r)
        assert np.array_equal(p['source'],[source(k,r)for k in GROUPS])
        for n in SIZES:
            for st,g in configs(n):
                for c in g:
                    a=p[tag(n,c.name)]
                    assert int(a['steps'])==st and all(a[k]==z for k,z in c.__dict__.items())
                    assert int(a['n'])==n and int(a['seed'])==adaptseed(r)
                    v.append(float(a['export']))
    assert len(v)==360 and max(v)<.001
    print('verified',len(v),max(v))
def run():
    device_settings()
    t=time.perf_counter()
    for r in range(20):
        fit_adapt(r)
        print('adaptive',r,round(time.perf_counter()-t,1),flush=True)
    verify()
if __name__=='__main__':run()
