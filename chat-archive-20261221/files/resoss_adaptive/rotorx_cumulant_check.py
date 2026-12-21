"""Colored Gaussian contraction identities and non-Gaussian counterexample."""
from rotorx_cumulant import *
def normal(rng,size):return (rng.normal(size=size)+1j*rng.normal(size=size))/np.sqrt(2.)
def expected(a,b,law,q,amplitude=1.):
    if law=='proper':r=0.
    elif law=='brown':r=.5*(np.exp(-(b-a)*q)-np.exp(-(b+a)*q))
    elif law=='jitter':r=np.exp(-2.*q)-np.exp(-3.*q)
    elif law=='radial':r=-q
    elif law=='bounded_ma':
        common=lambda k:max(5-2*k,0)
        r=-(common(b)-.5*(common(b-a)+common(b+a)))/25.
    else:raise KeyError(law)
    return amplitude*r
def exact():
    """Compute each Gaussian contraction directly, arbitrary correlated FIR."""
    rng=np.random.default_rng(2314400101)
    rows=[]
    for trial in range(64):
        a=normal(rng,4)
        omega=rng.uniform(-np.pi,np.pi)
        taps=normal(rng,(12,4,3))/np.sqrt(36.)
        def moment(lag):
            if lag<0:return moment(-lag).conj().T
            R=np.einsum('tik,tjk->ij',taps[lag:],taps[:len(taps)-lag].conj())
            return R+char(lag*omega)*np.outer(a,a.conj())
        vec={i:moment(i)for i in range(-10,11)}
        for l,k in DESIGNS:
            errors=[]
            for i,j in pairs(4).T:
                def pair(u,v):
                    total=0.
                    for r,s in ((i,j),(j,i)):
                        for t,w in ((i,j),(j,i)):
                            total+=vec[u-v][r,t]*vec[v-u][s,w]
                            total+=vec[u+v][r,w]*vec[-u-v][s,t]
                            total-=a[r]*a[s]*np.conj(a[t]*a[w])
                    return total*.25
                errors.append(abs(pair(l,k)-.5*pair(0,k-l)-.5*pair(0,k+l)))
            rows.append(dict(trial=trial,ell=l,k=k,error=max(errors)))
    high=max(r['error']for r in rows)
    if high>1.e-10:raise ArithmeticError(high)
    write('cumulant_gaussian',rows)
    print('complex Gaussian, exact',high,flush=True)
def synth(law,q,seed,N=65536):
    rng=np.random.default_rng(seed)
    omega=.237
    scale=np.array([1.,.9,1.1,.95])
    a=scale*char(np.array([.32,-.51,.22,1.4]))
    products=(scale[pairs(4)].prod(0)**2).mean()
    rows=[]
    for j in parts(N,2048):
        n=j.stop-j.start
        shape=(n,H)
        if law=='proper':z=np.ones(shape)
        elif law=='brown':z=char(np.cumsum(rng.normal(size=shape)*np.sqrt(q),axis=1))
        elif law=='jitter':z=char(rng.normal(size=shape)*np.sqrt(q))
        elif law=='radial':z=1.+rng.normal(size=shape)*np.sqrt(q)
        elif law=='bounded_ma':
            raw=char(rng.uniform(-np.pi,np.pi,size=(n,H+4)))
            z=sum(raw[:,i:i+H]for i in range(5))/np.sqrt(5.)
        else:raise KeyError(law)
        v=normal(rng,(n,2,H+4))
        # Correlated proper Gaussian noise, distinct delay and phase on each sensor.
        noise=np.stack([.11*v[:,0,k:k+H]*char(k*.37)+.07*v[:,1,4-k:H+4-k]for k in range(4)],axis=1)
        y=z[:,None,:]*a[None,:,None]*char(omega*I)+noise
        values=measures(y)
        if j.start==0:
            U=char(rng.normal(size=(n,4,1)))*char(rng.normal(size=(n,1,1))*I)
            symmetry=max(abs(measures(y*U)[k]-v).max()for k,v in values.items())
            if symmetry>1.e-8:raise ArithmeticError(symmetry)
        rows.append({k:v.mean(1)for k,v in values.items()})
    exacts={f'j{l}{k}':expected(l,k,law,q,products)for l,k in DESIGNS}
    exacts['gap']=exacts['j23']-exacts['j12']
    exacts['pseudo']=exacts['j14']-exacts['gap']
    exacts['window']=exacts['gap']+6.*exacts['pseudo']
    tab=[]
    for key,v in mixed(rows).items():
        se=v.std(ddof=1)/np.sqrt(len(v))
        tab.append(dict(seed=seed,n=N,law=law,variance=q,key=key,expected=exacts[key],observed=v.mean(),
                se=se,z=(v.mean()-exacts[key])/se,symmetry=symmetry))
    return tab
def test_interleaved(N=65536):
    rows=[]
    for j,law in enumerate(('brown','jitter')):
        seed=2314400130+j;rng=np.random.default_rng(seed)
        q=.025
        results=[]
        for sl in parts(N,768):
            n=sl.stop-sl.start
            x=rng.normal(size=(n,1,1,H))*np.sqrt(q)
            if law=='brown':x=x.cumsum(-1)
            orders=np.arange(1,5)
            z=(x+.13*I)*orders[None,:,None,None]
            anchors=rng.uniform(-np.pi,np.pi,size=(n,4,4,1))
            results.append(interleaved(char(z+anchors))[0])
        p=np.concatenate(results)
        for a,b in combinations_with_replacement(range(4),2):
            r=p[:,a,b]
            m=a+1;k=b+1
            expected=np.exp(-2.*q*(m*m+k*k))*np.sinh(m*k*q) if law=='brown'else 0.
            se=r.std(ddof=1)/np.sqrt(N)
            rows.append(dict(seed=seed,n=N,law=law,first=m,second=k,expected=expected,
                           observed=r.mean(),se=se,z=(r.mean()-expected)/se))
    write('cumulant_interleaved',rows)
    return rows
def check():
    exact()
    rows=[]
    for j,law in enumerate(('proper','brown','jitter','radial','bounded_ma')):
        r=synth(law,.04,2314400110+j)
        print(law,max(abs(v['z'])for v in r),flush=True)
        rows.extend(r)
    write('cumulant_simulation',rows)
    rows.extend(test_interleaved())
    high=max(abs(v['z'])for v in rows)
    if high>5.:raise ArithmeticError(high)
    print('simulation max |z|',high,flush=True)
if __name__=='__main__':check()
