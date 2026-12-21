"""Paired tests of learned transition likelihoods against independent quadrature."""
from common import *
from period_core import njit
from scipy.special import logsumexp
from markov_response import training,fit,score,transition,covariance,design,driver,evalfit
from markov_periodic import counts,evalgrid,sample,S
import markov_quad as mq
from period_store import dump,load

def stable(p,q,delta):
    # Sum q - p - p log(q/p) stably even for close estimates and underflow.
    small=np.abs(delta)<.25
    d=delta[small]
    a1=p[small]@(np.expm1(d)-d)
    a2=(q[~small]-p[~small]-p[~small]*delta[~small]).sum()
    return max(0.,a1+a2),.5*np.abs(p-q).sum()
def prepared(x,theta,order=8,stop=8.,span=1.,tail=False,extra=True):
    nodes,logprior,shape=mq.nodes(x,order,stop,span,tail)
    t=np.vstack([theta,nodes])
    direct=evalgrid(x,t,0)
    pdf=direct-logsumexp(direct[1:]+logprior)
    r=dict(t=t,lp=logprior,raw=direct,natural=counts(x),ref=pdf,prob=np.exp(logprior+pdf[1:]),shape=shape)
    if extra:
        alt=evalgrid(x,t,2)
        alt-=logsumexp(alt[1:]+logprior)
        r.update(alt=alt,mass=np.exp(logprior+alt[1:]))
    return r
def measure(d,ll):
    z=ll[1:]+d['lp']
    fit=ll-logsumexp(z)
    wt=np.exp(fit[1:]+d['lp'])
    delta=fit-d['ref']
    p=d['prob']
    kl,tv=stable(p,wt,delta[1:])
    t=d['t']
    target=np.abs(t[0]);T=np.abs(t[1:])
    mean=wt@T;ref=p@T
    stats=dict(kl=kl,tv=tv,ideal=.5+.5*tv,gain=fit[0],excess=-delta[0],
               mse=np.mean((mean-target)**2),bayes=np.mean((mean-ref)**2),
               bias=np.mean(mean-ref),var=np.mean(wt@((T-mean)**2)))
    if 'alt'in d:
        k,v=stable(d['mass'],wt,fit[1:]-d['alt'][1:])
        stats.update(kl_ref=k,tv_ref=v,ideal_ref=.5+.5*v)
    return stats

def configs():
    r={
        'raw':dict(mode='raw',order=4,noise='common'),
        'plain':dict(mode='plain',order=3),
        'plain2':dict(mode='plain',order=2),
        'ordinary':dict(noise='common'),
        'prior':dict(order=0),'small':dict(order=1),
        'shape':{},'separate':dict(mode='separate'),
        'shape3':dict(order=3),
        'obsPlain':dict(mode='plain',order=3,noise='common'),
        'alg':dict(hidden=True),
        'alg1':dict(hidden=True,order=1),'alg3':dict(hidden=True,order=3),
        'gen2':dict(hidden=True,mode='plain',order=2),
        'gen3':dict(hidden=True,mode='plain',order=3),
        'gen4':dict(hidden=True,mode='plain',order=4),
        'raw6':dict(hidden=True,mode='raw',order=6),
        'shared':dict(hidden=True,mode='separate'),
        'dc':dict(hidden=True,motion=0),
        'chord':dict(hidden=True,motion=1),
        'taylor2':dict(hidden=True,motion=2),
        'taylor3':dict(hidden=True,motion=3),
        'one':dict(hidden=True,passes=1),
        'two':dict(hidden=True,passes=2),
        'no_shape':dict(hidden=True,noise='common')}
    return r

def models(args,choices):
    t,x,y,z=args
    out={};times={}
    for k,c in choices.items():
        conf=c.copy()
        dbg=conf.pop('hidden',False)
        start=time.perf_counter()
        out[k]=fit(t,x,y,z if dbg else None,**conf)
        times[k]=time.perf_counter()-start
    return out,times

def signed(d):
    """Expand all sign images for unconstrained models; one observed truth point."""
    u=d['t'][1:]
    q=np.array([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])
    z=dict(d,t=np.vstack([d['t'][:1],(q[:,None,:]*u[None]).reshape(-1,2)]),
           lp=np.tile(d['lp'],4)-np.log(4.))
    for k in ('ref','raw','alt'):
        if k in d:z[k]=np.r_[d[k][0],np.tile(d[k][1:],4)]
    for k in ('prob','mass'):
        if k in d:z[k]=np.tile(d[k],4)/4.
    return z
def run(n=1024,seed=3500600000,tests=64):
    a=training(seed+n,n)
    start=time.perf_counter()
    b,timing=models(a,configs())
    print('fit',len(b),time.perf_counter()-start,flush=True)
    rr=[];tr=[]
    for k,v in b.items():
        tr.append(dict(key=k,n=n,time=timing[k],scale=v['scale'],sigma=v['sigma'],
              error=v['err'][-1] if len(v['err'])else v['sigma']))
    save(f'markov_fit_dev_{n}',tr)
    for T in (1,10,100):
        t,x=sample(seed+150000+T*1500,tests,T)
        for j,(theta,w)in enumerate(zip(t,x)):
            d=prepared(w,theta)
            calc={'actual':d['raw'],'reference':d['alt']}
            expanded=signed(d)
            for k,v in b.items():
                data=expanded if v['mode']=='raw' else d
                calc[k]=score(data['t'],v)@data['natural']
            for k,ll in calc.items():
                data=d if len(ll)==len(d['t']) else expanded
                rr.append(dict(n=n,T=T,i=j,key=k,**measure(data,ll)))
        save(f'markov_eval_dev_{n}',rr)
        print(n,T,time.perf_counter()-start,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
