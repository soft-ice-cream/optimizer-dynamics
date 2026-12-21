"""Independent exact and Monte Carlo checks for the shared-clock mixture proposition.
No datasets, network weights, optimizer state or training code are read.
"""
from pathlib import Path
import json
import numpy as np

DEST = Path(__file__).resolve().parent / 'clock_mixture.json'

def posterior(p, hint, accuracy):
    n = p*np.where(hint, accuracy, 1-accuracy)
    v = n+(1-p)*np.where(hint, 1-accuracy, accuracy)
    return n/np.maximum(1.e-24, v)

def observation(a, p, mode, seed=6850143, n=250000, accuracy=.8):
    if mode == 'exact':
        # Any real a in [0,1] is realised by two conjugate unit phasors.
        # Enumerate S, J, X and X' including every sign pair and hint.
        s, j, l, m = np.indices((2,2,2,2)).reshape(4,-1)
        prob = .25*np.where(s, p, 1-p)*np.where(j==s, accuracy, 1-accuracy)
        amp = np.sqrt(1-a*a)
        x, r = a+1j*(2*l-1)*amp, a+1j*(2*m-1)*amp
    elif mode == 'normal':
        rng = np.random.default_rng(seed)
        s = rng.random(n) < p
        j = (rng.random(n) >= accuracy) ^ s
        x, r = np.exp(1j*np.sqrt(-2*np.log(a))*rng.normal(size=(2,n)))
        prob = np.full(n, 1./n)
    else:
        raise ValueError(mode)
    return s, j, x, r, prob, posterior(p,j,accuracy)

def compute(a,p,mode='exact',coeff=None):
    s,j,x,r,prob,nu = observation(a,p,mode)
    v = 1-a*a
    d,g = (a*(1-p),p) if coeff is None else coeff
    y = np.where(s,x,r)
    def empirical(u, b, c):
        # Half gradients of the real loss w.r.t. two complex coefficients.
        return np.stack((d+g*u-b, g+d*u.conj()-c),axis=1)
    raw = empirical(x,y,y*x.conj())
    def mean(z):return (prob[:,None]*z).sum(axis=0)
    def var(z):return float((prob[:,None]*abs(z-mean(z))**2).sum())
    def expected(z):return (prob*z).sum()
    baseline = np.array([d+g*a-a, g+d*a-(a*a+p*v)])
    target = 2*v*(1-p*p)
    def validate(z,pred):
        delta = abs(mean(z)-baseline).max()
        err = abs(var(z)-pred)
        if mode=='exact':
            assert delta < 1.e-12 and err < 1.e-12
        else:
            # Deterministic seeded regression check, not an inferential threshold.
            assert delta < .015 and err < .02
        return dict(theory=float(pred),measured=var(z),absolute_error=float(err),mean_error=float(delta))
    rows = {}
    if coeff is None:
        assert abs(baseline).max() < 1.e-12
        rows['plain'] = validate(raw, target)
    floor = p*(1-p)*v*v
    scale = v*(3+a*a)
    acc=.8
    signal_prob = p*acc+(1-p)*(1-acc)
    signal_est = posterior(p,np.array([1,0]),acc)
    prior_var = p*(1-p)
    post_var = prior_var-np.sum(np.array([signal_prob,1-signal_prob])*(signal_est-p)**2)
    for case,w,mse in [
        ('oracle',s,0.), ('shared',1.,1-p), ('separate',0.,p),
        ('prior',p,prior_var), ('hard_hint',j,1-acc), ('posterior',nu,post_var)]:
        # Correction uses aux moments, not an ordinary squared loss evaluated on a soft label.
        u = w*x+(1.-w)*r
        c = w+(1.-w)*r*x.conj()
        aux = empirical(x,u,c)
        center = empirical(a+np.zeros_like(x),a,a*a+w*v)
        corrected = raw-aux+center
        predicted = floor+scale*mse
        rows[case] = validate(corrected,predicted)
        rows[case].update(weight_mse=float(mse),
                          measured_mse=float(expected((s.astype(float)-w)**2)))
        if mode=='exact':assert abs(rows[case]['measured_mse']-mse)<1.e-12
    assert abs(rows['shared']['theory']-target-(1-p)**2*v*(1+a*a)) < 1.e-12
    assert abs(rows['prior']['theory']-4*p*(1-p)*v)<1.e-12
    return dict(a=float(a),p=float(p),v=float(v),threshold=float((1-p)*(2+p*(1+a*a))/(3+a*a)),cases=rows)

def main():
    results = [compute(a,p,coeff=coef) for a in np.linspace(0,1,11)
               for p in np.linspace(0,1,21) for coef in (None,(.31+.6j,-.14+.23j))]
    cases = [r for group in results for r in group['cases'].values()]
    sigma, tau = 1.1,.48
    a = np.exp(-2*sigma**2*tau)
    rows = [compute(a,p,'normal') for p in [0.,.3,.5,.75,1.]]
    output = dict(exact=dict(distributions=len(results)//2,checks=len(cases),
                  max_abs_variance_error=max(x['absolute_error'] for x in cases),
                  max_abs_mean_error=max(x['mean_error'] for x in cases)),
                  normal=dict(sigma=sigma,tau=tau,seed=6850143,n=250000,hint_accuracy=.8,rows=rows))
    DEST.write_text(json.dumps(output,indent=2),encoding='utf8')
    print(output['exact'])
    print('threshold at p=.5',rows[2]['threshold'])
    for name,r in rows[2]['cases'].items():print(name,'%.6f %.6f'%(r['theory'],r['measured']))
if __name__ == '__main__':main()
