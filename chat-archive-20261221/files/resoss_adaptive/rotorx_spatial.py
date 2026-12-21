"""Conditional peer fusion after spatial covariance regularization."""
from rotorx_drop import *
from rotorx_drop_data import *
from rotorx_drop_pre import get as original
PRIORS=('plain','ridge','diagonal')
FIXED=('static','clock','band','reverse','clocklow','clockhigh','jitter','slope','anchored',
       'velocity','radial','tangent')
TEST=('rotor','d10','d30','d20','d05','d15','d25','tail')
def prior_diagonal(y,k):
    if k=='plain':return np.zeros((len(y),S)),H
    if k=='ridge':return np.ones((len(y),S)),H
    if k!='diagonal':raise KeyError(k)
    Q=np.sum(abs(y)**2,axis=1)-abs(y.sum(1))**2/(H+.08)
    assert np.min(Q)>0.
    return .5*Q,H+6
def changed(x,y,m,kind,nu,variance=None,ceiling=None,refine=1):
    if kind=='static':
        mu=y['measured']+y['center']
        size=y['conditional']*radius(y,np.ones((1,1)))[:,0]
        return np.column_stack([angular(mu,size,nu),mu])
    sigma=np.sqrt(variance)
    scale=np.sqrt(ceiling)if ceiling is not None else float(sigma)
    count=max(48,int(np.ceil(9.*m*scale/.035)))*refine
    t=np.linspace(-9.,9.,2*count+1)
    w=-.5*t*t;w[[0,-1]]-=np.log(2.)
    z=char(t[None,:]*np.asarray(sigma).reshape(-1,1))
    if kind=='radial':
        z=1.+t[None,:]*sigma
        v=1.+m*t[None,:]*sigma
    elif kind=='tangent':
        z=1.+1j*t[None,:]*sigma
        v=1.+1j*m*t[None,:]*sigma
    else:
        v=z**m
        if kind=='reverse':z=z.conj()
        elif kind=='band':z=None
        elif kind!='clock':raise KeyError(kind)
    a=radius(y,v)
    b=0. if z is None else np.log(radius(x,z))
    p=softmax(w-nu*(np.log(a)+b),axis=1)
    mu=y['measured'][:,None]+y['center'][:,None]*v
    power=a*y['conditional'][:,None]
    f=(p*angular(mu,power,nu)).sum(1)
    g=(p*mu).sum(1)
    return np.column_stack([f,g])
def fixed(history,current,m,h,seconds,frequency=None,priors=PRIORS,refine=1):
    v,o,carrier,scale,quality=transform(history,current,m,h,frequency)
    base=temporal(h,seconds)
    t=h*seconds/.2
    variance=.001*t
    result={}
    for k in priors:
        def belief(j):
            a=v[:,:,:,j];b=o[:,:,j]
            prior,nu=prior_diagonal(a,k)
            return posterior(a,b,base,penalty=prior[:,None,:]),nu
        x,nu=belief(0);y,other=belief(1)
        assert nu==other
        z={}
        for kind in ('static','clock','band','reverse','radial','tangent'):
            z[kind]=changed(x,y,m,kind,nu,variance,refine=refine)
        for key,size in [('clocklow',.1*variance),('clockhigh',10.*variance),
                         ('jitter',.004),('slope',.001*t*t/4.),('anchored',.004*((h+5.5)/9.5)**2)]:
            z[key]=changed(x,y,m,'clock',nu,size,refine=refine)
        omega=np.minimum(.25,quality[:,1]*(h+5.5)**2)
        ratio=np.zeros((len(v),2),complex)
        levels=np.array([.0005,.002,.01,.05,.25])
        bins=np.searchsorted(levels,omega)
        for j,level in enumerate(levels):
            pick=bins==j
            if not pick.any():continue
            cut=lambda u:{key:a[pick]for key,a in u.items()}
            ratio[pick]=changed(cut(x),cut(y),m,'clock',nu,omega[pick],level,refine)
        z['velocity']=ratio
        assert set(z)==set(FIXED)
        result.update({k+'_'+name:value*carrier[:,None]for name,value in z.items()})
    return result
def one_tag(tag,m):
    loc=CACHE/f'spatial_{tag}_{m}.npz'
    if loc.exists():return
    d,src=stage(tag,m)
    frequency0=velocity(d['hist'],m)
    f=tuple(np.repeat(p,4,axis=0)for p in frequency0)
    rows=[];chunks=[]
    for j,h in enumerate(GRIDS[tag]):
        t=time.perf_counter()
        x,r=observations(d,src,j)
        dt=DURATION.get(tag,.2)
        small=[]
        for sl in parts(len(x),192):
            small.append(fixed(x[sl],r[sl],m,h,dt,tuple(v[sl]for v in f)))
        out=mixed(small)
        k=np.arange(1,len(x),113)
        ref=fixed(x[k],r[k],m,h,dt,tuple(v[k]for v in f),refine=2)
        eps=max(abs(out[name][k]-val).max()for name,val in ref.items())
        if eps>1.e-5:raise ArithmeticError(('quadrature',tag,m,h,eps))
        row=dict(tag=tag,m=m,h=h,records=d['n'],seconds=time.perf_counter()-t,
               refine=eps,high=max(abs(a[:,0]).max()for a in out.values()))
        print(tag,m,h,round(row['seconds'],2),eps,flush=True)
        rows.append(row);chunks.append(out)
    values={k:np.stack([z[k]for z in chunks],axis=1).reshape(d['n'],4,len(chunks),2)for k in chunks[0]}
    d0,z=original(tag,m)
    assert np.array_equal(d0['note'],d['note'])
    for k,s in [('plain_static','trend'),('plain_clock','clock1'),('plain_band','band1'),
                ('plain_reverse','reverse1'),('plain_clocklow','clock0'),('plain_clockhigh','clock2'),
                ('ridge_static','reg2')]:
        error=abs(values[k]-z[s]).max()
        if error>1.e-6:raise ArithmeticError((k,s,error))
        for row in rows:row['match_'+k]=error
    a={k:x.astype('F')for k,x in values.items()}
    archive(loc,dict(**a,note=d['note'],grid=GRIDS[tag]))
    write('spatial_cost_'+tag+'_'+str(m),rows)
def run(tags):
    for tag in tags:
        for m in (2,3,4):one_tag(tag,m)
if __name__=='__main__':run(sys.argv[1:]or TEST)
