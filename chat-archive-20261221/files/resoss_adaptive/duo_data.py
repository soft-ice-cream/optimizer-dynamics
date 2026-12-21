"""Supervise two directional gains of a nonreciprocal continuation of a Hamiltonian force."""
from duo_plan import *
import duo_physics as ph
import duo_obs as obs
import duo_moments as dm
from math import comb
def raw_proxy(data,m,tau=TAU):
    q,p,F,G=data[:4]
    a=F+(.5*(q*q+p*p)-F)*np.exp(-G*tau)
    v=G*F
    raw=tau*.25*np.column_stack([m*m*comb(2*m-2,m-1)*(.5*a[:,0])**(m-1)*a[:,1]/v[:,0],
                  comb(2*m,m)*(.5*a[:,0])**m/v[:,1]])
    return raw[:,:,None]*np.eye(2)
def one(data,m,t,kind='extra',tau=TAU,refine=False):
    out={}
    if kind in ('test','plain','rb','extra'):
        y,full=ph.labels(data,m,t,tau,fast=True)
        if kind=='test':return y,{}
        out=dict(hard=dm.poly(t/AMP))
        if kind=='plain':return y,out
        out.update(rb=dm.raw_integral(t,full['path'],full['energy']))
        if kind=='rb':return y,out
    if kind not in ('extra','local','teacher','force','prior'):raise ValueError('Unknown label family')
    if kind=='teacher':
        y=ph.labels(data,m,t,tau,fast=True)[0]
    else:
        v,ell=ph.labels(data,m,t,tau,blind=True)
        if kind=='extra'and not np.allclose(v,y,atol=1.e-8,rtol=1.e-8):raise ArithmeticError('Clock or innovation mismatch')
        y=v
    law=obs.teacher(data,m,y,tau)
    if kind=='force':return y,dict(score=ell['fc'])
    if kind in ('extra','prior'):
        p={k:0.*law[k]for k in ('s','H')}
        B,_=dm.control(p,law['M'],3,6)
        out.update(prior=dm.correct(t,ell['fc'],B))
        if kind=='prior':return y,out
    if refine:
        from duo_precision import gate
        def choose(M,degree):return gate(law,M,degree=degree)
    else:
        def choose(M,degree):return dm.control(law,M,degree,16 if degree==4 else 14)
    B,T=choose(law['M'],3)
    out.update(teacher=T)
    if kind=='teacher':return y,out
    out.update(local=dm.correct(t,ell['fc'],B))
    if kind=='extra':
        H=choose(law['Mheat'],3)[0]
        R=choose(raw_proxy(data,m,tau),3)[0]
        G=choose(law['M'],4)[0]
        D=choose(law['M'],2)[0]
        out.update(heat=dm.correct(t,ell['heat'],H),path=dm.correct(t,full['path'],R),
              heatFixed=dm.correct(t,ell['heat'],B),pathFixed=dm.correct(t,full['path'],B),
              weak=dm.correct(t,ell['fc'],np.broadcast_to(np.eye(5,9),B.shape)),
              local4=dm.correct(t,ell['fc'],G,degree=4),local2=dm.correct(t,ell['fc'],D,degree=2),
              wrong=dm.correct(t,ell['heat']-ell['clock'],B),
              score=ell['fc'],score_raw=full['path'],score_heat=ell['heat'],peak=full['peak'])
    return y,out
def build(n,m,base,mode='trial',refine=False):
    rows=[]
    for j in range(0,n,256):
        size=min(256,n-j)
        d=ph.draws(size,K,m,base+j//256)
        t=np.random.default_rng(base+1000+j//256).uniform(-AMP,AMP,(size,2))
        kind='extra'if mode=='trial'and j<N else('rb'if mode=='trial'else mode)
        y,lab=one(d,m,t,kind,refine=refine)
        r=dict(theta=t,obs=y)
        for k,v in lab.items():r[k if k.startswith('score')or k=='peak'else 'label_'+k]=v
        rows.append(r)
    x={k:np.concatenate([v[k]for v in rows if k in v])for k in rows[0]}
    if not all(np.isfinite(v).all()for v in x.values()):raise ArithmeticError('Invalid physical arrays')
    feat=[obs.features(b,m)for b in np.array_split(x.pop('obs'),max(1,n//512))]
    x.update(m=m,amp=AMP,tau=TAU,seed=base,y={k:np.concatenate([v[k]for v in feat])for k in feat[0]})
    return x
def check():
    rows=[]
    for m in (1,2,3):
        s=1980004100+m*5000
        ref=build(512,m,s)
        for kind in ('local','prior','teacher','force','rb','plain','test'):
            d=build(512,m,s,kind)
            err=max(max(abs(d['y'][k]-ref['y'][k]).max()for k in ref['y']),
                    max(abs(d[k]-ref[k]).max()for k in d if k!='y'and isinstance(d[k],np.ndarray)))
            assert err<1.e-9 and d['seed']==ref['seed']
            rows.append(dict(m=m,method=kind,err=err))
        print(m,'M2',{k:round(float((v*v).sum(1).mean()),4)for k,v in ref.items()if k.startswith('label_')},flush=True)
    save('duo_data_check',rows)
if __name__=='__main__':check()
