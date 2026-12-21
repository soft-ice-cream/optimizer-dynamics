"""Finite-law and independent LP checks for selective endpoint updates."""
from common import np,save
from scipy.optimize import linprog,OptimizeWarning
import warnings
from ends_geo_bound import gain,reward
import ends_geo_pf_action as action

def optimal(r,level):
    p=(1.-abs(r))*.5
    n=len(r)
    out=[]
    for coeff in (np.ones(n),1.-4.*p):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
            fit=linprog(-coeff/n,A_ub=(p-level/3.)[None],b_ub=[0.],
                        bounds=(0.,1.),method='highs',options={'threads':1})
        if not fit.success:raise ArithmeticError(fit.message)
        out.append(-fit.fun)
    return out

def one(seed):
    g=np.random.default_rng(seed)
    n=int(g.integers(4,40))
    h=g.normal(size=n)*g.choice([.1,1.,2.,4.])
    r=np.tanh(h)
    f=h+g.normal(size=n)*g.choice([0.,.01,.1,.5,3.])
    if seed%3==1:f=np.round(f,1)
    if seed%17==0:f[:]=0.
    f=np.r_[f,-f];r=np.r_[r,-r]
    z=abs(np.tanh(f));p=.5*(1.-z)
    assert abs(np.mean(r))<1.e-12
    B=np.mean(gain(r)-reward(f,r))
    plans=action.plan(0,g.normal(size=128)*g.choice([.5,1.,2.,4.]))
    margin=np.full(5,np.inf)
    active=0
    for level in action.LEVELS:
        qmax,umax=optimal(r,level)
        for item in plans:
            if item['level']!=level:continue
            v=dict(zip(action.KEYS,action.evaluate(f,r,B,item)))
            if item['threshold']<=1.:active+=1
            q=v['coverage']
            exact=np.array([q*level-v['wrong']-v['safe'],q*level-v['harm']-v['damage'],
                    v['actual']-v['benefit'],v['upper_coverage']-qmax,v['upper_benefit']-umax])
            margin=np.minimum(margin,exact)
    # Direct test of the fixed-coverage comparison to the oracle selector.
    order=np.argsort(z)[::-1]
    acc=np.cumsum(r[order]*np.sign(f[order]))/np.arange(1,len(f)+1)
    best=np.cumsum(np.sort(abs(r))[::-1])/np.arange(1,len(r)+1)
    q=np.arange(1,len(r)+1)/len(r)
    bound=np.min(B-q*gain(.5*(best-acc)))
    assert min(bound,*margin)>-1.e-8,(seed,bound,margin)
    return dict(seed=seed,n=len(r),active=active,budget=B,fixed=bound,
        probability=margin[0],damage=margin[1],benefit=margin[2],
        upper_coverage=margin[3],upper_benefit=margin[4])

def check():
    rows=[one(3012530000+i)for i in range(96)]
    save('ends_geo_pf_action_check',rows)
    print('active',sum(x['active']for x in rows),
          {k:min(x[k]for x in rows)for k in list(rows[0])[4:]})

if __name__=='__main__':check()
