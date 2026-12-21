"""Counterexamples: nonlinear posterior controls with mismatched averaging.

The target is E[(mu - t)Y] = 0 for t equiprobable and Y = a*t + R[0].
Randomized Sobol replicates are used only as an integration diagnostic.
For the two analytic signs, see 传感器后验与二点最优校正.md.
"""
from common import np,save
from scipy.stats import qmc
from scipy.special import ndtri,gammaincinv,expit
from gramaudit_sigma import LO,HI
from gramaudit_sigma_rb import reflected_sigma,posterior_variance


START=3180977000
REPS=16
BITS=14
CASES=(3,12,48)
AMPL=(.001,.04,.20)


def one(K,seed,bit=BITS):
    rng=qmc.Sobol(d=3,scramble=True,seed=seed)
    x=rng.random_base2(bit)
    sigma=LO+(HI-LO)*x[:,0]
    R=sigma*ndtri(x[:,1])
    E=R*R+2.*sigma**2*gammaincinv(K-.5,x[:,2])
    z=sigma**-2
    zr=reflected_sigma(sigma,E,K)**-2
    zw=reflected_sigma(sigma,E,K+.5)**-2
    zdup=reflected_sigma(sigma,2.*E,2*K)**-2
    zv=1./posterior_variance(E,K)
    assert np.all(zw>=zr-1.e-9)
    # Exact conditional precision average given E.
    from scipy.special import gammainc,gammaincc
    a=E*.5/HI**2
    b=E*.5/LO**2
    def mass(t):
        return np.where(a>t,gammaincc(t,a)-gammaincc(t,b),gammainc(t,b)-gammainc(t,a))
    zu=2.*(K-.5)*mass(K+.5)/(mass(K-.5)*E)
    assert np.all(zu>=zv-1.e-10)
    rows=[]
    for amp in AMPL:
        # By t -> -t, R -> -R symmetry we can use t=1 in all expectations.
        Y=amp+R
        def mu(h):
            return np.tanh(amp*Y*h)
        def loglike_y(h):
            return .5*np.log(h)+np.logaddexp(-.5*(Y-amp)**2*h,-.5*(Y+amp)**2*h)
        def loglike_R(h):
            return K*np.log(h)-.5*E*h
        u,v=mu(z),mu(zr)
        control=.5*(u+v)
        vals={
            'correct':Y*(control-1.),
            'shape':.5*Y*(mu(zw)-v),
            'duplicate':.5*Y*(mu(zdup)-v),
            'plugin':Y*(mu(zv)-control),
            'precision':Y*(mu(zu)-control),
            'prior_weight':Y*(u-v)*(expit(loglike_R(z)-loglike_R(zr))-.5),
            'evidence_weight':Y*(u-v)*(expit(loglike_y(z)-loglike_y(zr))-.5),
            'plugin_slope':R*R*(zv-zu),
        }
        assert np.min(vals['shape'])>=-1.e-12
        assert np.max(vals['plugin_slope'])<=1.e-12
        for method,vv in vals.items():
            assert np.isfinite(vv).all()
            rows.append(dict(K=K,amp=amp,seed=seed,bits=bit,method=method,bias=vv.mean()))
    return rows


def run():
    rows=[]
    allrows=[]
    for i,K in enumerate(CASES):
        group=[]
        for j in range(REPS):group+=one(K,START+100*i+j)
        allrows+=group
        for amp in AMPL:
            for method in sorted(set(r['method']for r in group)):
                x=np.array([u['bias']for u in group if u['method']==method and u['amp']==amp])
                assert len(x)==REPS
                rows.append(dict(K=K,amp=amp,method=method,reps=REPS,bits=BITS,
                                 bias=x.mean(),se=x.std(ddof=1)/np.sqrt(REPS),
                                 scaled=(x.mean() if method=='plugin_slope' else x.mean()/amp)))
    save('gramaudit_sigma_wrong_raw',allrows)
    save('gramaudit_sigma_wrong',rows)
    for r in rows:
        if r['amp']==.04:
            print(r['K'],r['method'],format(r['bias'],'.7g'),format(r['se'],'.3g'),flush=True)


if __name__=='__main__':run()
