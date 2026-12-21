"""Calibration and matched conditional tangent directions.

Inputs always contain one visible query at a time. Training pools query times.
"""
from rotorx_tangent import *
DIRECTIONS={'shared':('brown',1.),'split':('brown',0.),'reverse':('brown',-1.),
            'jitter':('jitter',1.),'bend':('bend',1.),'drift':('speed',0.),
            'unscaled':('brown',1.)}
RIDGE=(1.e-5,1.e-3,.01,.1,1.)
def direction(z,m,name):
    k,c=DIRECTIONS[name]
    a=combine(z,k,m,c)
    if name=='unscaled':return a
    return a/(100.+z[k+'_jx']+m*m*z[k+'_jy'])
def score(z,m,name):
    k,c=DIRECTIONS[name]
    return z[k+'_ex']+m*m*z[k+'_ey']+c*m*z[k+'_ec']
def design(z,m):
    return dict(base=z['base'],features=z['features'],**{k:direction(z,m,k)for k in DIRECTIONS})
def select(b,mask):
    return {k:v[mask]for k,v in b.items()}
def projection(a,y,reg,constrained):
    n,d=a.shape
    z=(a.conj().T@a).real/n+reg*np.eye(d)
    b=(a.conj().T@y).real/n
    coef=np.linalg.solve(z,b)
    if constrained and coef[-1]<0:
        coef[-1]=0.
        coef[:-1]=np.linalg.solve(z[:-1,:-1],b[:-1])
    return coef
def fit(tr,y,val,v):
    """Real coefficients, RMS column standardization only from the train fold."""
    gap=y-tr['base']
    out={}
    for name in DIRECTIONS:
        d=tr[name]
        denom=np.mean(abs(d)**2)
        raw=np.mean((d.conj()*gap).real)/denom if denom>1.e-25 else 0.
        for flag,coeff in [('raw_',max(0.,raw)),('signed_',raw)]:
            est=bound(val['base']+coeff*val[name])
            out[flag+name]=dict(feature=np.zeros(8),coefficient=coeff,reg=None,
                               valid=np.mean(abs(est-v)**2),direction=name)
    for name in ('plain',*DIRECTIONS):
        x=tr['features'];b=val['features']
        if name!='plain':
            x=np.concatenate([x,tr[name][...,None]],axis=-1)
            b=np.concatenate([b,val[name][...,None]],axis=-1)
        x=x.reshape(-1,x.shape[-1])
        rms=np.sqrt(np.mean(abs(x)**2,axis=0)).clip(1.e-12)
        best=np.inf
        for reg in RIDGE:
            w=projection(x/rms,gap.ravel(),reg,name!='plain')/rms
            estimate=bound(val['base']+b@w)
            err=np.mean(abs(estimate-v)**2)
            if err<best:
                best=err
                out[name]=dict(feature=w[:8],coefficient=w[-1]if name!='plain'else 0.,
                               reg=reg,valid=err,direction=name)
    for key,p in out.items():
        err=np.mean(abs(predict(val,p)-v)**2)
        if abs(err-p['valid'])>1.e-10:raise ArithmeticError((key,err,p))
    return out
def predict(b,method):
    d=b['base']+b['features']@method['feature']
    if method['coefficient']!=0.:d=d+method['coefficient']*b[method['direction']]
    return bound(d)
