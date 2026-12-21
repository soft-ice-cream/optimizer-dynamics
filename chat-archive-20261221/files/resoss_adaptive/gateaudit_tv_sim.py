"""Finite Monte Carlo diagnostics for the post-hoc endpoint-free bounds.

All draws are from mixtures of normalized approximating models. They are not
physical terminal states. In particular these checks are not the WXYZ test.
"""
from common import np, save, table
from gateaudit_tv import OLD, GUARD, old_data, predicted, unpack, components
from gateaudit_mix import protect
from gateaudit_density import reference
from gate_curve import DESIGN, _integrate, phase_rotation, CUBIC, MULT
from scipy.special import logsumexp
from math import sqrt

SEED = 3182955000
SAMPLES = 4096


def hermite(T,z):
    return np.einsum('nijk,ni,nj,nk->n',T,z,z,z)/6.-.5*np.einsum('nijj,ni->n',T,z)


def radial_t(g,n):
    return g.normal(size=(n,4))*np.sqrt(4./g.chisquare(4,size=(n,1)))


def poly(g,T):
    # Rejection envelope phi(z) * [3+h*(r^6/3+6r^2)], h = ||T||^2/6.
    # Normalizing constants for the radial pieces are 3, 64h and 24h.
    n = len(T)
    z = np.empty((n,4))
    h = np.square(T).sum((1,2,3))/6.
    ids = np.arange(n)
    while len(ids):
        v = h[ids]
        choose = g.random(len(ids))*(3.+88.*v)
        degrees = np.where(choose<3.,4,np.where(choose<3.+24.*v,6,10))
        r2 = g.chisquare(degrees)
        a = g.normal(size=(len(ids),4))
        a *= np.sqrt(r2/np.square(a).sum(1))[:,None]
        sv = hermite(T[ids],a)
        chance = (1.+np.square(1.+sv))/(3.+v*(r2**3/3.+6.*r2))
        assert np.min(chance)>0. and np.max(chance)<=1.+1.e-12
        accept = g.random(len(ids))<chance
        z[ids[accept]] = a[accept]
        ids = ids[~accept]
    return z


def draw_x(g,which,u,T):
    n = len(which)
    out = g.normal(size=(n,4))
    for j in range(1,8):
        ids = np.flatnonzero(which==j)
        if not len(ids):continue
        z = out[ids]
        if j==1:
            sample = z+u[ids]
        if j in (2,4):
            sv = hermite(T[ids],z)
            p = (1.+np.tanh(np.tanh(sv)))/2.
            sign = np.where(g.random(len(ids))<p,1.,-1.)
            sample = u[ids]+z*(sign*(1. if j==2 else sqrt(.78)))[:,None]
        if j==3:
            sample = u[ids]+poly(g,T[ids])
        if j==5:
            sample = 2.*z
        if j==6:
            sample = radial_t(g,len(ids))
        if j==7:
            sample = u[ids]*(1.+g.normal(size=(len(ids),1)))+z
        out[ids] = sample
    return out


def draw_model(g,d,F,G,weights,angles,prior,n,guard=True):
    ids = g.choice(len(prior),size=n,p=prior)
    k = g.choice(8,size=n,p=weights)
    f = np.where(g.random((n,1))<.5,F[ids],G[ids])
    e,u,W,T = unpack(f)
    x = draw_x(g,k,u,T)
    a = e+np.linalg.solve(W,x[:,:,None])[:,:,0]
    b = (a[:,0::2]+1j*a[:,1::2])*np.exp(1j*angles[ids,None]*d.freq)
    y = np.stack((b.real,b.imag),axis=-1).reshape(n,4)
    if guard:
        outer = g.random(n)<GUARD
        y[outer] = radial_t(g,int(outer.sum()))
    return y


def evaluate(F,d,angles,prior,y,weights,guard=True):
    # Stride-zero broadcast avoids storing duplicate fields for the same
    # visible design. The likelihood calculation is from the original solver.
    m = len(angles)
    field = np.broadcast_to(F,(len(y),m,38))
    values = _integrate(field,np.arange(m)[:,None],np.ones((m,1)),
                        phase_rotation(angles,d,False),np.log(prior),y,MULT,CUBIC)
    logp = logsumexp(values,b=weights,axis=1)
    return protect(logp[:,None],y)[:,0] if guard else logp


def metrics(logp,logq,signed=None):
    diff = logp-logq
    s = np.tanh(.5*diff)
    # signed=(p-q)/(2*proposal). Normally this is s. For m=161 the
    # difference lives entirely on the angular tail, which has its own
    # importance proposal so that a rare angle cannot dominate the estimate.
    a = s if signed is None else signed
    ratio = 2.+(2./3.)*s**2
    np.divide(diff,s,out=ratio,where=abs(s)>1.e-6)
    values = dict(tv=abs(a),h2=a*s/(1.+np.sqrt(1.-s*s)),
                  kl=a*(2.*s+(1.+s)*(ratio-2.)),reference_abs=(1.+s)*abs(a)*ratio,balance=a)
    data = {k:v.mean() for k,v in values.items()}
    data.update({k+'_se':v.std(ddof=1)/sqrt(len(v)) for k,v in values.items()})
    assert np.isfinite(list(data.values())).all()
    return data


def mixture_checks():
    rows = []
    ref = {(r['group'],int(r['index']),int(r['m'])):r for r in table('gateaudit_tv_fields')}
    for j,k in enumerate(OLD):
        # The stress choice uses only the central-field label, no observations.
        stress = max(range(24),key=lambda i:float(ref[k,i,21]['field']))
        chosen = sorted(set([0,stress]))
        F,w,_,angles,prior = old_data(k,chosen)
        for l,i in enumerate(chosen):
            for q,m in enumerate((11,21,161)):
                a,b = F[l],predicted(F[l:l+1],m)[0]
                seed = SEED+1000*j+10*i+q
                signed = None
                if m==161:
                    mask = abs(np.arange(-160,161))>80
                    assert np.array_equal(a[~mask],b[~mask])
                    tail = prior[mask].sum()
                    p = prior[mask]/tail
                    y = draw_model(np.random.default_rng(seed),DESIGN[k],a[mask],b[mask],
                                   w[l],angles[mask],p,SAMPLES,False)
                    lp,lq = [evaluate(f[mask],DESIGN[k],angles[mask],p,y,w[l],False)for f in (a,b)]
                    signed = (1.-GUARD)*tail*np.tanh(.5*(lp-lq))
                else:
                    y = draw_model(np.random.default_rng(seed),DESIGN[k],a,b,w[l],angles,prior,SAMPLES)
                x = [evaluate(f,DESIGN[k],angles,prior,y,w[l])for f in (a,b)]
                row = metrics(*x,signed=signed)
                v = ref[k,i,m]
                bounds = {name+'_bound':float(v[name])for name in ('tv','h2','kl','reference_abs')}
                rows.append(dict(group=k,index=i,stress=int(i==stress),m=m,seed=seed,n=SAMPLES,**row,**bounds))
        print('finite mixture',k,len(rows),flush=True)
    save('gateaudit_tv_montecarlo',rows)


def individual_checks():
    # Same coordinate perturbations for all eight experts. The reference
    # densities use full 4x4x4 traces, not the bound's polynomial lift.
    rows = []
    n = 8192
    for j,size in enumerate((.005,.05,.3)):
        rng = np.random.default_rng(SEED+7000+j)
        f = rng.normal(size=(1,38))*.15
        g = f+size*rng.normal(size=(1,38))
        H,TV,*_ = components(f,g)
        for i in range(8):
            parts = [unpack(v)for v in (f,g)]
            rand = np.where(rng.random((n,1))<.5,f,g)
            E,u,W,T = unpack(rand)
            x = draw_x(rng,np.full(n,i),u,T)
            y = E+np.linalg.solve(W,x[:,:,None])[:,:,0]
            logp = []
            for center,shift,L,K in parts:
                z = (y-center)@L[0].T
                q = reference(z[None],shift,K)[0,:,i]+np.linalg.slogdet(L[0])[1]
                logp.append(q)
            r = metrics(*logp)
            rows.append(dict(scale=size,expert=i,n=n,tv_bound=TV[0,i],h2_bound=H[0,i],**r))
    save('gateaudit_tv_experts',rows)
    print('expert checks',len(rows),flush=True)


if __name__=='__main__':
    individual_checks()
    mixture_checks()
