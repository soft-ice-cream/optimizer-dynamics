"""Single-scalar physical and ordinary corrections to the static prediction."""
from rotorx_tangent import *
SIGNED=('scale','confidence','temperature','precision')
OTHERS=('base','constant','square','cube','split','reverse','first','target',
        'white','white_inv','white_rate','speed_split','acceleration',*SIGNED)
def terms(z,m,step,gaps):
    r=float(step)/.2
    t=H-1+np.asarray(gaps)
    b=z['base']
    a=combine(z,'brown',m)
    w=combine(z,'jitter',m)
    out=dict(rate=a*r,constant=a,square=a*r**2,cube=a*r**3,
        split=combine(z,'brown',m,0.)*r,reverse=combine(z,'brown',m,-1.)*r,
        first=z['brown_gx']*r,target=(m*m)*z['brown_gy']*r,
        white=w,white_inv=w/r,white_rate=w*r,
        speed_split=t*combine(z,'speed',m,0.)*r**2,
        acceleration=(t**3/64.)*combine(z,'bend',m)*r**4,
        scale=b,confidence=b*(1.-abs(b)**2),
        temperature=z['temperature'],precision=z['precision'])
    assert set(out)==set(OTHERS[1:])|{'rate'}
    if not all(np.isfinite(x).all()for x in out.values()):raise ArithmeticError
    return out
def fit_scalar(base,features,y):
    out={}
    for key,g in features.items():
        numer=float(np.sum((g.conj()*(y-base)).real))
        denom=float(np.sum(abs(g)**2))
        raw=numer/denom if denom>1.e-20 else 0.
        out[key]=raw if key in SIGNED else max(0.,raw)
    if any(out[k]!=out['rate']for k in ('constant','square','cube')):raise AssertionError('Train time units')
    return out
def apply_model(base,directions,params):
    out={k:bound(base+q*directions[k])for k,q in params.items()}
    out['base']=base
    return out
def estimate(history,current,m,h,q_per_second,seconds):
    """Deployment using calibrated per-second Brownian phase variance."""
    if not(0.<=q_per_second<np.inf and 0.<seconds<np.inf):raise ValueError
    z=accurate(history,current,m,h)
    return bound(z['base']+float(seconds*q_per_second)*combine(z,'brown',m))
