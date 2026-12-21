"""Comparable physics and analytical data generation for fixed compute trials."""
from common import *
import period_bounded as bounded
import period_tangent_bound as tangent
import period_flow_fast_bounded as fast
from period_tangent_resonant import labels as reference
from period_shift import clock_stats,mask
from period_core import draws,njit,TAU,S
from rbteacher import teacher_law,conditional_gate,posterior_mean,project
from posterior_gate import coupling,AMP
from posterior_moments import polynomials
from posterior_data import pr,proxies,load,dump
from math import sqrt,exp
from math import comb
from functools import lru_cache
@njit
def shape_stats(xi,q,gamma,heat,m,t,tau):
    n,K=xi.shape[:2];h=tau/(K*S)
    path=np.zeros((n,3))
    for i in range(n):
        a=exp(-2*gamma[i,0]*h);b=exp(-2*gamma[i,1]*h)
        wx=-h*a/sqrt(heat[i,0]*(1.-a*a));wy=-h*b/sqrt(heat[i,1]*(1.-b*b))
        H=0.;D=0.
        for k in range(K):
            for j in range(S):
                v=bounded.derivatives(q[i,k,0,j],q[i,k,1,j],m)
                d=.5 if k==j==0 else 1.
                x=wx*d*v[0];y=wy*d*v[1]
                H+=x*xi[i,k,0,j]+y*xi[i,k,1,j];D+=x*x+y*y
        path[i,0]=H+t[i]*D;path[i,1]=-D
    return path
def supervision(data,m,y,t,L,k=6,amp=AMP):
    P,Q=polynomials(t/amp,k)
    static=proxies(data,m)
    prev=static['energy']
    a=teacher_law(data,m,y)
    B=conditional_gate(a,np.maximum(prev,-a[:,1]),k=k)
    def apply(l):
        term=amp*l[:,None]*Q-P
        return P+(B@term[...,None])[...,0]
    return P,Q,prev,a,apply
def heat_path_energies(data,m,tau=TAU):
    # Mid-window actions of the uncoupled averaged system. For a full
    # carrier E[q^(2j)] = binom(2j,j) * (r^2/2)^j. Since m-1<m the
    # q1^(2m-2) and q2^2 factors have no common nonconstant harmonic.
    q,p,F,G=data[:4]
    a=F+(.5*(q*q+p*p)-F)*np.exp(-G*tau)
    v=G*F
    raw=tau*.25*(m*m*comb(2*m-2,m-1)*(.5*a[:,0])**(m-1)*a[:,1]/v[:,0]
                  +comb(2*m,m)*(.5*a[:,0])**m/v[:,1])
    heat=tau*2.**(-m-1)*(m*m*a[:,0]**(m-1)*a[:,1]/v[:,0]+a[:,0]**m/v[:,1])
    return heat,raw
def simulate(data,m,t,mode,r,k=6):
    if mode in ('test','plain','raw','teacher'):
        y,q,_=bounded.simulate(data,m,t)
        if mode=='test':return y,{}
        hard=polynomials(t/AMP,k)[0]
        if mode=='raw':
            p=shape_stats(data[7],q,data[3],data[2],m,t,TAU)
            raw=p[:,0]+p[:,1]*t
            d=dict(label_rb=posterior_mean(p,k),path=raw*r)
            return y,dict(label_hard=hard,**d)
        if mode=='teacher':
            aux=teacher_law(data,m,y)
            return y,dict(label_teacher=posterior_mean(aux,k))
        return y,dict(label_hard=hard)
    if mode=='all':
        y,ell=tangent.generate(data,m,t,mode='all')
        P,Q,prev,a,apply=supervision(data,m,y,t,ell,k)
        return y,dict(label_all=apply(ell),minimum=ell*r)
    if mode not in ('fc','extra','fc_basic','fc_flow'):raise KeyError(mode)
    y,raw,F,coeff,_=fast.parts(data,m,t)
    v=tangent.resonant_speed(data,m,y)
    early=F+np.einsum('nkl,nkl->n',coeff,v)
    last=np.sum(data[8][:,-1,:,-2:],axis=2)
    last[mask(data),1]=0.
    ell=early-np.einsum('ni,ni->n',last,v[:,-1])
    if mode=='fc_flow':
        return y,dict(force_clock=ell*r,energy=proxies(data,m)['energy'])
    if mode=='fc_basic':
        p,q=polynomials(t/AMP,k)
        return y,dict(label_prior=project(p,AMP*ell[:,None]*q-p,proxies(data,m)['energy']))
    P,Q,prev,a,apply=supervision(data,m,y,t,ell,k)
    d=dict(label_local=apply(ell))
    if mode=='extra':
        Mheat,Mraw=heat_path_energies(data,m)
        def own(L,M):
            B=conditional_gate(a,np.maximum(M,-a[:,1]),k=k)
            return P+(B@(AMP*L[:,None]*Q-P)[...,None])[...,0]
        d.update(label_hard=P,label_heat=apply(F),label_joint=apply(raw),label_untrimmed=apply(early),
                 label_heatOwn=own(F,Mheat),label_pathOwn=own(raw,Mraw),
                 label_prior=project(P,AMP*ell[:,None]*Q-P,prev),force_clock=ell*r,
                 force=F*r,path=raw*r,energy=prev,noproj=early*r,dh=a[:,0],dj=-a[:,1])
    return y,d
def build(n,m,origin,mode):
    parts=[]
    for j in range(0,n,256):
        size=min(n-j,256)
        d=draws(size,12,m,origin+j//256)
        z=np.random.default_rng(origin+1000+j//256).standard_normal(size)
        t,r=coupling(z)
        y,info=simulate(d,m,t,mode,r)
        parts.append(dict(z=z,theta=t,jac=r,obs=y,**info))
    x={k:np.concatenate([a[k]for a in parts])for k in parts[0]}
    x.update(y=pr.features(x.pop('obs'),m),m=m,seed=origin,amp=AMP)
    return x
def train_set(n,large,m,origin):
    # All controls are separate calls. Every observation must match its paired copy.
    block=build(large,m,origin,'plain')
    for mode,size in [('extra',n),('raw',large//2),('teacher',n),('all',n)]:
        w=build(size,m,origin,mode)
        for k in w['y']:
            if not np.allclose(w['y'][k],block['y'][k][:size],atol=2.e-8,rtol=1.e-10):
                raise ArithmeticError('Observation mismatch')
        for k,v in w.items():
            if k in ('y','amp','m','seed'):continue
            if k in block:
                shared=min(len(block[k]),len(v))
                if not np.allclose(block[k][:shared],v[:shared],atol=2.e-8,rtol=1.e-10):
                    raise ArithmeticError(f'Duplicate statistic mismatch for {k}')
                if len(v)<=len(block[k]):continue
            block[k]=v
    return block
def check():
    rows=[]
    for m in (1,2,3):
        origin=1753000000+m*10000
        q=build(512,m,origin,'extra')
        p=build(512,m,origin,'fc')
        r=build(512,m,origin,'raw')
        e=build(512,m,origin,'fc_flow')
        u=build(512,m,origin,'fc_basic')
        y,ref,_=reference(draws(256,12,m,origin),m,q['theta'][:256])
        vals=dict(label=np.max(abs(q['label_local']-p['label_local'])),
                  path=max(abs(q['path']-r['path'])),flow=max(abs(q['force_clock']-e['force_clock'])),
                  prior=np.max(abs(u['label_prior']-q['label_prior'])),
                  core=max(abs(ref['force_clock']*q['jac'][:256]-q['noproj'][:256])),
                  sensor=np.max(abs(pr.features(y,m)['odd']-q['y']['odd'][:256])))
        assert max(vals.values())<1.e-8
        rows.append(dict(m=m,**vals))
    save('efficiency_data_check',rows)
    print(rows,flush=True)
if __name__=='__main__':check()
