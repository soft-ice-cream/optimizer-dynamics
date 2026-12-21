"""Train one selector on seven designs, with no data from the new designs."""
from gate_transfer import *
SIZES=(512,8192)
TARGET='slow'
FITS=['slow','plain','raw','raw_cv','anti','full','physical_full','linear','no_skew','slow_tensor']
CONTROLS=['first','bias','prior','global','plain','raw','raw_cv','anti','anti_half',
          'full','physical_full','linear','no_skew','slow_tensor']
def assignment(r,n=8192):
    # Exactly balanced to within one example, fixed round-robin order.
    return (np.arange(n)+r)%len(GROUPS)
def pooled_data(r,n=8192):
    idx=assignment(r,n)
    output={}
    for j,k in enumerate(GROUPS):
        u=load(trainpath(k,r))
        assert int(u['seed'])==source(k,r)
        for name in ('local','slow','X','Xphysical'):
            b=u['a'][name]
            if name not in output:output[name]=np.empty((n,)+b.shape[1:],dtype=b.dtype)
            output[name][idx==j]=b[:(idx==j).sum()]
    return output
def poolpath(r):return ROOT/'gatetrans_models'/f'pooled_{r:02d}.npz'
def poolseed(r):return 4020000000+r*40000
def poolconfig(n):
    steps,reg=(60,.01)if n==512 else (150,.0001)
    C=lambda key,**kw:Config('local',key,reg,**kw)
    conf=[C('slow'),C('plain'),C('plain',raw='design'),C('slow',raw='design'),C('anti'),
          C('full'),C('full',physical=True),C('linear'),C('plain',gaussian=True),Config('slow','slow',reg)]
    assert len(FITS)==len(conf)
    return steps,conf
def tag(n,name):return str(n)+'_'+name
def train_pool(r,device='cuda'):
    path=poolpath(r)
    if path.exists():return
    a=pooled_data(r);s=poolseed(r);p={'seed':s,'source':np.array([source(k,r)for k in GROUPS])}
    for n in SIZES:
        start=time.perf_counter()
        steps,c=poolconfig(n)
        idx=assignment(r,n)
        p[tag(n,'composition')]=np.bincount(idx)
        for batch,items,names in ((n,c,FITS),(n//2,[c[4]],['anti_half'])):
            j,w=next(trainbank(a,batch,items,s,steps=[steps],device=device))
            assert j==steps and len(w)==len(names)
            for name,u in zip(names,w):
                if 'raw'in name:
                    assert np.array_equal(np.where(u['mask'])[0],np.arange(12,23))
                p[tag(n,name)]=u
        p[tag(n,'global')]=emp(a,n,'local')
        p[tag(n,'seconds')]=time.perf_counter()-start
    dump(path,p)
def classify(b,n,p):
    v=b['local']
    a={'first':v[:,0],'bias':v[:,7],'prior':logsumexp(v+np.log(PRIOR),axis=1),
       'global':logsumexp(v+np.log(p[tag(n,'global')]),axis=1)}
    for name in FITS+['anti_half']:
        net=p[tag(n,name)]
        assert int(net['n'])==(n//2 if name=='anti_half'else n)
        a[name]=predict(b,net)
    names=[TARGET]+CONTROLS
    assert sorted(names)==sorted(a)
    return names,np.column_stack([a[name]for name in names])
def check():
    maxexport=0.
    for r in range(20):
        p=load(poolpath(r))
        assert int(p['seed'])==poolseed(r) and np.array_equal(p['source'],[source(k,r)for k in GROUPS])
        for n in SIZES:
            st,conf=poolconfig(n)
            for name,c in zip(FITS+['anti_half'],conf+[conf[4]]):
                x=p[tag(n,name)]
                assert int(x['steps'])==st and all(x[q]==v for q,v in c.__dict__.items())
                assert int(x['seed'])==poolseed(r)
                maxexport=max(maxexport,float(x['export']))
            g=p[tag(n,'global')]
            assert abs(g.sum()-1.)<1.e-9 and min(g)>0.
            assert np.array_equal(p[tag(n,'composition')],np.bincount(assignment(r,n)))
            assert np.ptp(p[tag(n,'composition')])<=1
    assert maxexport<.001
    print('export',maxexport)
def run():
    device_settings()
    t=time.perf_counter()
    for r in range(20):
        train_pool(r)
        print('pool',r,round(time.perf_counter()-t,2),flush=True)
    check()
if __name__=='__main__':run()
