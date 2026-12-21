"""Evaluate training trajectories once across many distinct source-fold priors."""
from rotorx_prior_data import *
from rotorx_run import partitions
def multichunk(hist,current,m,t,prior,h=.08,limit=35.):
    n=len(hist);nf,N=prior.shape
    x=unit_energy(np.column_stack([hist[:,:,0],current]))
    y=unit_energy(np.column_stack([hist[:,:,1],np.zeros(n,complex)]))
    grid=phases(N,t)
    idx=(np.arange(N)*m)%N
    hx=np.fft.fft(x[:,:H],n=N)+x[:,H,None]*grid[:,H]
    hy=np.fft.fft(y[:,:H],n=N)[:,idx]
    ell=-(H+1)*np.log(H+1+h-abs(hx)**2)-H*np.log(H+h-abs(hy)**2)
    ell-=ell.max(axis=1,keepdims=True)
    i,j=np.nonzero(ell>=-limit)
    values=[]
    for piece in parts(len(j),8192):
        a,b=i[piece],j[piece]
        c=idx[b]
        grid_t=grid[c,-1].conj()
        spot=derivatives(x[a]*grid[b],y[a]*grid[c],grid_t,t,h,PRIMARY)
        f=spot['base'];terms={'base':f}
        for name in PRIMARY:
            for k in ('x','y','c'):
                e=spot[name+'_e'+k]
                terms[name+'_e'+k]=e
                terms[name+'_num'+k]=e*f+(spot[name+'_n'+k]if k!='x'else 0.)
        ysum=hy[a,b];r=abs(ysum)**2
        denom=H+h
        p=-(H+1.)/(denom+1.-abs(hx[a,b])**2)-H/(denom-r)
        dh=-(2.*denom+1.-r)/((denom+1.)*denom)*(.5*table(h)(r)+r*table(h)(r,1))
        terms.update(inv=ell[a,b],therm=ell[a,b]*f,prior=p,amplitude=p*f+ysum*grid_t*dh)
        values.append(np.column_stack(list(terms.values())))
    values=np.concatenate(values)
    boundaries=np.searchsorted(i,np.arange(n+1))
    out=np.empty((n,nf,len(terms)),complex)
    for k,(l,r)in enumerate(zip(boundaries,boundaries[1:])):
        w=prior[:,j[l:r]]+ell[k,j[l:r]]
        w=np.exp(w-w.max(axis=1,keepdims=True))
        w/=w.sum(axis=1,keepdims=True)
        out[k]=w@values[l:r]
    vals={name:out[:,:,j]for j,name in enumerate(terms)}
    f=vals['base']
    result=dict(base=f,temperature=vals['therm']-vals['inv']*f,
                precision=vals['amplitude']-vals['prior']*f)
    for name in PRIMARY:
        for k in ('x','y','c'):
            result[name+'_g'+k]=vals[name+'_num'+k]-vals[name+'_e'+k]*f
    return result
def check():
    d=rate.sample('rotor',2)
    bank0=bank(.2,4096)
    sel=np.arange(0,len(d['note']),137)
    h=d['hist'][sel];r=d['ref'][sel,-1]
    z=multichunk(h,r,2,H-1+8,bank0)
    idx=np.arange(len(sel))%24
    actual=evaluate(h,r,2,8,N=4096,limit=45.,prior=(bank0,idx))
    rows=[]
    for k in KEYS:
        err=abs(z[k][np.arange(len(idx)),idx]-actual[k])
        rows.append(dict(key=k,n=len(idx),high=err.max(),mean=err.mean()))
    val=max(r['high']for r in rows)
    if val>1.e-5:raise ArithmeticError(rows)
    print('parallel prior check',val,flush=True)
    write('prior_multicheck',rows)
def filepath(f):return CACHE/f'prior_train_{f}.npz'
def build():
    check()
    d=rate.sample('rotor',2)
    bank0=bank(.2,4096)
    seen=[]
    for j,gap in enumerate(HORIZONS):
        t=time.perf_counter()
        parts0=[]
        for sl in parts(len(d['hist']),40):
            h=d['hist'][sl];r=d['ref'][sl,j]
            parts0.append(multichunk(h,r,2,H-1+gap,bank0))
        seen.append(mixed(parts0))
        print('train',gap,round(time.perf_counter()-t,1),flush=True)
    for f in range(24):
        a,b,c=partitions(d,f)
        vals={k:np.stack([z[k][a,f]for z in seen],axis=1)for k in KEYS}
        vals.update(idx=np.flatnonzero(a),source=d['source'][a],fold=f)
        archive(filepath(f),vals)
def get_train(d,f):
    v=load(filepath(f))
    a,b,c=partitions(d,f)
    assert int(v.pop('fold'))==f
    assert np.array_equal(v.pop('source'),d['source'][a])
    assert np.array_equal(v.pop('idx'),np.flatnonzero(a))
    return v,a
if __name__=='__main__':build()
