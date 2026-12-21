"""Re-evaluate every primary gain from held-out features and exported weights.

Only standard files, NumPy/SciPy/Numba. Caches are read-only. If omitted, use
--regenerate to re-create only the required inputs in memory. Never retrains.
"""
from common import ROOT,np,save,table,sys
from scipy.special import roots_legendre, ndtr
from numba import njit
from math import exp,sqrt,log,erf
from cmath import exp as cexp

CONFIG={'local':(2048,180),'hard':(2048,180),'hard4':(4096,180),'hard8':(8192,280),
        'rb4':(4096,180),'pathOwn':(2048,180),'heatOwn':(2048,180),'prior':(2048,180),
        'teacher':(2048,180),'all1':(1024,90),'all':(2048,180),'fm8':(8192,320),
        'fcflow':(2048,320),'analytic':(0,0)}
MODELS=ROOT/'efficiency_models'
CACHE=ROOT/'efficiency_cache'
SCORES=ROOT/'efficiency_scores'
A=.8

@njit
def vertex(a,b):
    endpoint=abs(a)-.5*b
    if b>abs(a):
        return .5*a*a/b
    return endpoint

@njit
def exponential(u,v,x,h):
    return exp(x*(u-.5*v*x)-h)

@njit
def residual_values(z,obs,alpha,nodes,weights):
    # Exact common constant -alpha_2/2 drops out of both mixture components.
    n=len(z)
    out=np.empty((n,3))
    for i in range(n):
        q=erf(z[i]/sqrt(2.))
        u=A*obs[i,0]+alpha[i,0]
        U=A*obs[i,1]+alpha[i,0]
        v=A*A*obs[i,2]-3.*alpha[i,1]
        V=A*A*obs[i,3]-3.*alpha[i,1]
        p=min(1.-1.e-12,max(1.e-12,obs[i,4]))
        h=max(vertex(u,v),vertex(U,V))
        xq=(1.-p)*exponential(u,v,q,h)+p*exponential(U,V,q,h)
        total=0.
        moment=0.
        left=0.
        for k in range(len(nodes)):
            t=nodes[k]
            y=.5*(q+1.)*(t+1.)-1.
            a=weights[k]*((1.-p)*exponential(u,v,t,h)+p*exponential(U,V,t,h))
            b=weights[k]*((1.-p)*exponential(u,v,y,h)+p*exponential(U,V,y,h))
            total+=a
            moment+=t*a
            left+=b
        out[i,0]=log(2.*xq/total)
        out[i,1]=.5*(q+1.)*left/total
        out[i,2]=A*moment/total
    return out

@njit
def velocity(z,t,w):
    d=sqrt(2.-t*t)
    h=z*t/d
    a=2.*t*t-1.
    f=w[0]+a*w[1]+(w[2]+a*w[3])*h+.5*(w[4]+a*w[5])*h*h+.25*(w[6]+a*w[7])*h*h*h
    return cexp(-.5*h*h)*f/d

@njit
def flow_values(z,weights,steps):
    # Differentiate the implemented RK4 transport by a complex perturbation.
    # This path entirely bypasses the analytic velocity derivative.
    e=1.e-20
    out=np.empty((len(z),3))
    for i,q in enumerate(z):
        x=complex(q,e)
        h=-1./steps
        for k in range(steps):
            a=1.-k/steps
            p=h*velocity(x,a,weights[i])
            r=h*velocity(x+.5*p,a+.5*h,weights[i])
            s=h*velocity(x+.5*r,a+.5*h,weights[i])
            t=h*velocity(x+s,a+h,weights[i])
            x+=(p+2.*r+2.*s+t)/6.
        der=x.imag/e
        assert der>0.
        out[i,0]=.5*(q*q-x.real*x.real)+log(der)
        out[i,1]=.5+.5*erf(x.real/sqrt(2.))
        out[i,2]=der
    return out

def raw_data(m,u):
    seed=1770000000+m*2500000+u*70000
    cache=CACHE/f'trial_{m}_{u}.npz'
    if cache.exists() and '--regenerate' not in sys.argv:
        with np.load(cache,allow_pickle=False) as p:
            data={tag:{k:p[tag+'__'+k]for k in ('seed','z','theta','jac','y_odd','y_even')}
                  for tag in ('train','test')}
    elif '--regenerate' in sys.argv:
        from efficiency_data import build
        data={}
        for tag,offset in [('train',0),('test',12000)]:
            d=build(8192,m,seed+offset,'test')
            data[tag]={'y_odd':d['y']['odd'],'y_even':d['y']['even'],
                       **{k:d[k] for k in ('seed','z','theta','jac')}}
    else:
        raise FileNotFoundError('Physical features omitted. Re-run with --regenerate.')
    for tag,offset in [('train',0),('test',12000)]:
        seq=data[tag]
        s=seed+offset
        assert int(seq['seed'])==s
        z=np.concatenate([np.random.default_rng(s+1000+k).standard_normal(256) for k in range(32)])
        assert np.array_equal(seq['z'],z) and seq['y_odd'].shape==(8192,21)
        assert abs(A*(2.*ndtr(z)-1.)-seq['theta']).max()<1.e-14
        assert abs(A*np.sqrt(2./np.pi)*np.exp(-.5*z*z)-seq['jac']).max()<1.e-14
    return data['train'],data['test'],seed

def head(z,train,test,key,seed):
    n,steps=CONFIG[key]
    p=key+'__'
    if key=='analytic':
        return np.zeros((8192,2)),0.,0
    assert (z[p+'seed'],z[p+'n'],z[p+'steps'],z[p+'bs'])==(seed+5000,n,steps,128)
    assert z[p+'amp']==A
    f=key in ('fm8','fcflow')
    assert int(z[p+'width_hidden'])==(32 if f else 24)
    assert z[p+'cap']==(0. if f else 2.)
    assert str(z[p+'family'])==('flow'if f else 'residual')
    ids=np.random.default_rng(seed+5001).integers(n,size=128*steps)
    v=train['y_even'][:n]
    w=train['y_odd'][:n]
    pars=[v.mean(0),np.maximum(v.std(0),.001),np.sqrt(np.mean(w*w,axis=0)+1.e-6)]
    delta=max(np.max(abs(z[p+k]-r)) for k,r in zip(('mean','sd','width'),pars))
    v=np.clip((test['y_even']-pars[0])/pars[1],-5.,5.)
    w=np.clip(test['y_odd']/pars[2],-5.,5.)
    both=np.vstack([np.hstack([w,v]),np.hstack([-w,v])])
    for j in range(3):
        both=both@z[p+'w'+str(j)].astype(float).T+z[p+'b'+str(j)]
        if j<2:
            both=both/(1.+np.exp(-both))
    plus,minus=np.split(both,2)
    parity=np.r_[-1.,-1.,1.,1.,-1.,-1.,1.,1.] if f else np.r_[-1.,1.]
    coeff=.5*(plus+minus*parity)
    return (coeff if f else 2.*np.tanh(.5*coeff)),delta,len(np.unique(ids))

def run():
    nodes,weights=roots_legendre(80)
    rows=[]
    reserved=set()
    pool=[]
    gains={(int(r['m']),int(r['u']),r['key']):float(r['gain']) for r in table('efficiency_runs')}
    for m in (1,2,3):
        for u in range(24):
            tr,d,s=raw_data(m,u)
            new={s+k+b for b in (0,1000,12000,13000) for k in range(32)}
            new.update({s+5000,s+5001,s+5051,s+5791})
            assert not (new&reserved) and len(new)==132
            reserved |= new
            pool.extend([tr['z'],d['z']])
            obs=np.column_stack([d['y_odd'][:,5:7],d['y_even'][:,5:7],d['y_even'][:,8]])
            with np.load(MODELS/f'r_{m}_{u}.npz',allow_pickle=False)as z,np.load(SCORES/f'r_{m}_{u}.npz',allow_pickle=False)as scores:
                ix=list(scores['keys'])
                stat=scores['stat']
                peek=scores['peek']
                assert int(scores['seed'])==s and int(z['seed'])==s+5000
                for key in CONFIG:
                    b,err,nseen=head(z,tr,d,key,s)
                    isflow=b.shape[1]==8
                    out=flow_values(d['z'],b,24)if isflow else residual_values(d['z'],obs,b,nodes,weights)
                    assert np.isfinite(out).all() and err<1.e-10
                    idx=ix.index(key)
                    expected=stat[idx]
                    col=2 if isflow else 3
                    ee=np.max(abs(out[:128,:col]-peek[idx,:,:col]),axis=0)
                    g=out[:,0]
                    pit=out[:,1]
                    coverage=(abs(pit-.5)<=.45).mean()
                    mse=0. if isflow else np.mean((out[:,2]-d['theta'])**2)
                    assert gains[m,u,key]==expected[0]
                    rows.append(dict(m=m,u=u,key=key,n=CONFIG[key][0],nseen=nseen,normalization=err,
                        mean=g.mean(),gain_error=abs(g.mean()-expected[0]),sd_error=abs(g.std(ddof=1)-expected[1]),
                        minimum_error=abs(g.min()-expected[2]),coverage=coverage,coverage_error=abs(coverage-expected[3]),
                        pit_error=abs(pit.mean()-expected[4]),mse_error=(0. if isflow else abs(mse-expected[7])),
                        peek_gain=ee[0],peek_cdf=ee[1],peek_mean=(0. if isflow else ee[2]),
                        min_derivative=out[:,2].min() if isflow else 1.))
            if u%4==3:print(m,u,len(rows),flush=True)
    assert len(np.unique(np.concatenate(pool)))==8192*144
    assert len(rows)==72*len(CONFIG)
    save('efficiency_audit_gain',rows)
    for field in ('normalization','gain_error','sd_error','minimum_error','coverage_error','pit_error',
                  'mse_error','peek_gain','peek_cdf','peek_mean'):
        print(field,max(r[field] for r in rows),flush=True)
    for k in CONFIG:
        print(k,'records sampled',np.mean([r['nseen']for r in rows if r['key']==k]),flush=True)
    assert max(r['gain_error'] for r in rows)<1.e-7

if __name__=='__main__':
    run()
