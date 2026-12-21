"""Calibrate weak diffusion labels using only observed one-order moments."""
from rotorx_weak_learn import *
import rotorx_local as local

def powers(d,h=H):
    u=local.products(d)
    # D3-D1, equal lag-weighting via the low-noise covariance.
    attenuation=u@local.analytic(1.)
    energy=np.mean(np.sum(abs(d)**2,axis=2),axis=1)
    z=np.sum(d[:,1:]*d[:,:-1].conj(),axis=2)
    coherent=abs(z.mean(1))
    phase=unit(z)
    residual=phase*unit(z.mean(1,keepdims=True)).conj()
    first=np.angle(residual)
    second=np.angle(phase[:,1:]*phase[:,:-1].conj())
    return dict(atten=attenuation,power=energy,coherent=coherent,first=first,second=second)

def auxiliary(x,y):
    a,b=powers(x),powers(y)
    E=a['power']*b['power'];A=a['coherent']*b['coherent']
    dot=lambda a,b:np.mean(a*b,axis=1)
    cov=lambda a,b:(dot(a,b)-a.mean(1)*b.mean(1))*a.shape[1]/(a.shape[1]-1.)
    vals=dict(dx=a['atten'],dy=b['atten'],xx=a['coherent']**2,yy=b['coherent']**2,xy=A,both=E)
    for name,z in (('velocity',cov(a['first'],b['first'])),
                   ('angle',cov(np.sin(a['first']),np.sin(b['first']))),
                   ('allan',.5*dot(a['second'],b['second']))):
        vals[name+'_power']=z*E
        vals[name+'_coherent']=z*A
    return vals

def response(keys,w):
    # Sum of W[r,t] exp((2-r)*L) (1+H/G)^t.
    W=np.zeros((6,5))
    for (r,a,b,k),z in zip(keys,w):
        if k in ('xc','yc'):continue
        W[r,b:a]+=z/(a-b)
    if abs(W.sum()-1.)>1.e-7:raise ArithmeticError('unit slope')
    return W
def fit_panel(d,prefix):
    n=len(next(iter(d.values())))
    keys=list(d);R=np.column_stack(list(d.values()));D=design(keys)
    a=np.arange(n)%2==0
    exact=np.array([k[:3]==(2,1,0)for k in keys])
    stable=np.array([k[0]==2 for k in keys])
    full=np.ones(len(keys),bool)
    basis=np.array([k[-1]=='balanced'for k in keys])
    settings=dict(first=(full,'first'),second=(full,'second'),drift=(full,'drift'),
                  fixed=(stable,'first'),exact=(exact,'first'),simple=(basis,'first'))
    if prefix.startswith('unit'):settings={k:settings[k]for k in ('first','drift','fixed')}
    values={};meta={}
    for name,(sel,degree)in settings.items():
        out=np.zeros(n);weight=np.zeros(len(keys))
        for keep in (a,~a):
            X=R[~keep][:,sel]
            w=coefficients(X.T@X/len(X),D[sel],degree)
            weight[sel]+=w*keep.mean()
            out[keep]=R[keep][:,sel]@w
        values[prefix+'_'+name]=out
        meta[prefix+'_'+name]=response(keys,weight)
    if not prefix.startswith('unit'):
        for key,x in d.items():
            r,b,c,k=key
            if k=='balanced'and (r,b,c)in ((1,1,0),(2,1,0),(2,2,0)):
                label=f'{prefix}_{r}{b}{c}'
                values[label]=x;meta[label]=response([key],[1.])
    return values,meta
def scaled(d,s):
    return {k:v*s for k,v in d.items()}
def observe_calibration(n,m,q,noise,law,kind,sign,seed,include_units=True,extras=None):
    rng=np.random.default_rng(seed)
    cov=[];panels={'frame':[],'point':[]}
    norm=lambda x:x/np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1.e-14)
    if include_units:panels['unit']=[]
    for sl in parts(n,256):
        u,x,y=model.sample(sl.stop-sl.start,m,rng,q,noise,law,sign,kind)
        cur=auxiliary(x,y)
        if extras is not None:cur.update(extras(x,y,m))
        cov.append(dict(u=u,**cur,**model.rivals(x,y,m),**baseline.additional(x,y,m)))
        for label in ('frame','point'):panels[label].append(measure_fast(x,y,m,label))
        if include_units:panels['unit'].append(measure_fast(norm(x),norm(y),m,'frame'))
    z=mixed(cov);u=z.pop('u')
    C=z.pop('response')
    for old in ('ordinary_fit','physical_fit'):z[old]=model.old.crossfit(C,m,H,old)
    full=z.pop('full')
    z['aggregate_loose']=model.old.crossfit(full,m,H,'flat_fit')
    meta={}
    for mode,parts0 in panels.items():
        values=mixed(parts0)
        if mode=='unit':
            for key in ('both','xy'):
                p,t=fit_panel(scaled(values,z[key]),'unit'+key)
                z.update(p);meta.update(t)
        else:
            p,t=fit_panel(values,mode)
            z.update(p);meta.update(t)
            z[mode+'_noise']=values[2,1,0,'noise']
    return u,z,meta
def exposure(a,m):
    def floor(x):return np.maximum(x,.1*max(1.e-12,x.mean()))
    def variance(d,v):
        # Stable branch of 1-exp(-2q). This estimate needs only the first derivative.
        z=np.clip(d/floor(v),0.,.85)
        return -.5*np.log1p(-z)
    v=variance(a['dx'],a['xx']);w=variance(a['dy'],a['yy'])
    L=np.minimum(.8,.5*(m*v+w))
    A=floor(a['xy'])*np.exp(.5*(v+w))
    G=A*np.exp(-2.*L)
    return v,w,L,A,G
def invert(Y,W,L,G):
    q=np.arange(len(W))
    # Fixed-point iterations remain local. Cap corrections that would
    # otherwise be dominated by a nearly vanishing energy estimate.
    C=np.exp((2.-q[None,:])*L[:,None])@W
    H=Y.copy()
    for _ in range(5):
        a=1.+np.clip(H/G,-.38,.55)
        factor=np.polynomial.polynomial.polyval(a,C.T,tensor=False)
        H=Y/np.clip(factor,.5,2.)
    return H
def restored(a,meta,m):
    v,w,L,A,G=exposure(a,m)
    out={}
    for key,W in meta.items():
        if key not in a:continue
        if key.endswith(('_exact','_second','_210')):continue
        out[key+'_cal']=invert(a[key],W,L,G)
    for key in ('velocity','angle','allan'):
        for suffix in ('power','coherent'):
            label=key+'_'+suffix
            if label not in a:continue
            z=a[label]
            if suffix=='coherent':z=z*np.exp(.5*(v+w))
            amp=G*np.expm1(np.clip(z/A,-.6,.6))
            out[label+'_cal']=amp
    for label in ('interleaved_power','interleaved_coherent'):
        if label not in a:continue
        z=a[label]
        if label.endswith('coherent'):z=z*np.exp(.5*(v+w))
        c=np.arcsinh(np.clip(z/A*np.exp(2.*(v+w)),-.65,.65))
        out[label+'_cal']=z*np.exp((2.-m)*v+w)*2./(1.+np.exp(-c))
    return out
def trial_cal(n,m,q,noise,law,kind,sign,seed):
    u,z,meta=observe_calibration(n,m,q,noise,law,kind,sign,seed)
    estimate=model.fit(u,z,kind,(),seed)
    estimate.update(restored(estimate,meta,m))
    truth=model.truth(model.NODES,q,m,sign,law,kind)
    return {k:model.MASS@((v-truth)**2)for k,v in estimate.items()if k not in ('dx','dy','xx','yy','xy','both')}
def pilot_cal():
    out=[]
    for m in (2,3,4):
        for j,(law,q,noise,kind)in enumerate(PILOT):
            begin=time.perf_counter()
            a=[]
            for i in range(8):
                seed=2316990000+1000*m+20*j+i
                a.append(trial_cal(2048,m,q,noise,law,kind,2*(i%2)-1,seed))
            v={k:np.mean([r[k]for r in a])for k in a[0]}
            for key,risk in v.items():
                out.append(dict(m=m,case=j,law=law,q=q,noise=noise,kind=kind,key=key,risk=risk))
            print(m,j,round(time.perf_counter()-begin,1),sorted(v,key=v.get)[:3],
                  *[round(v[t]/v['aggregate_loose'],2)for t in ('frame_drift','frame_first_cal','frame_fixed_cal','frame_drift_cal','point_first_cal','point_drift_cal')],flush=True)
    write('exposure_pilot',out)
if __name__=='__main__':pilot_cal()
