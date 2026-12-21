"""True 32-step oscillator diagnostic for a sensor-conditioned control variate.

The fixed physical budget tests a variance identity. No trained test error is
inferred. Each real trajectory is shared across all sensor candidate schemes.
"""
from common import np,save,table,time,sys
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from readrisk_core import feature
from slowpair import mix,proxy
from gramaudit_orbit import four,posterior
from gramaudit_sigma import (AMP,axis,oriented,tensor,fixed,nearby,
                             information,optimum)
from gramaudit_sigma_check import statics,stats
from scipy.special import softmax

KEY=3180520000
PILOT=3180502000
BATCH=128
REPEAT=32
TESTS=tuple((K,m,j) for K in (12,48,192,768,3072)
            for m in (1,3) for j in range(3))
METHODS=('first','axis','oriented','ordinary','local2','local4')
FIELDS=('raw','reduced','pure','null','target','residual',
        'raw_minus_reduced','reduced_minus_null','null_minus_target',
        'shift','upper','known','after','population','ceiling',
        'gradient','inner','singleton','cross','antithetic')


def hypotheses(x,s,c,m,K,la):
    first=np.repeat(s[:,None,:],2,axis=1)
    first[:,1,0]=nearby(s,K,2)[0][:,0,1]
    yield 'first',first
    yield 'axis',axis(x,s,c,m,K,la)
    yield 'oriented',oriented(x,s,c,m,K,la)
    yield 'ordinary',fixed(s,2)
    yield 'local2',tensor(s,K,2)
    yield 'local4',tensor(s,K,4)


def directions(g):
    return np.stack([np.ones_like(g),np.sin(.5*g)],axis=-1)


def slow_limit(M):
    # Both directions use the anchor choice made for J=1.
    mat=M[:,0]
    idx=(mat[:,1,1]>mat[:,0,0]).astype(int)
    z=np.arange(len(idx))
    e=np.linalg.eigh(mat)[1][:,:,-1]
    diag=M[z,:,idx,idx]
    ray=np.einsum('ni,nkij,nj->nk',e,M,e)
    tr=np.trace(M,axis1=2,axis2=3)
    factor=optimum(2)[1]
    targets=dict(first=factor*M[:,:,0,0],axis=factor*diag,
                 oriented=factor*ray,ordinary=np.zeros_like(tr),
                 local2=factor*tr,local4=optimum(4)[1]*tr)
    return targets,tr,factor*np.linalg.eigvalsh(M)[:,:,-1]


def compute(K,m,la,n,seed):
    b=la/np.sqrt(K)
    d=draws(n,K,m,seed)
    x,c=statics(d)
    s=d[6]
    t=np.random.default_rng(seed+1).uniform(-1.,1.,n)
    z=gaussian(d,m,la)[2]
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    up,un=proxy(x,z,t,m,la)
    frame=mix.frame(z,m,la/K,x=x)
    obs,w,slope,_,r,R=frame
    # White-score feature. The student never uses latent statics.
    def gx(y):
        return ((AMP/3.)*feature(y,m)[:,0])[:,None]
    gp,gn,ap,an=map(gx,(yp,yn,up,un))
    jp,jn,rp,rn=map(lambda v:directions(v[:,0]),(gp,gn,ap,an))
    tdiff=(.5*t/b)[:,None]*((jp-jn)-(rp-rn))
    common=.5*((gp*jp-ap*rp)+(gn*jn-an*rn))-tdiff
    null_coeff=(AMP/3.)*np.einsum('nkd,k->nd',obs,slope)*R
    null_coeff=null_coeff[:,:2]+null_coeff[:,2:]
    var0=np.mean(obs[:,:,:2]**2+obs[:,:,2:]**2,axis=1)*.5
    sh=np.sqrt(np.clip(var0,.018**2,.16**2))
    upper=2.*K*np.sum((sh-s)**2,axis=1)
    a,p=four(t)
    def mu(e):
        return tuple((v/b)[:,None] for v in posterior(e,t,a,p,AMP*b))
    e0=stats(frame,s[:,None,:],c[:,None,:])
    kp,kn=mu(e0)
    known=common+.5*((ap-kp)*rp+(an-kn)*rn)
    check=.5*(gp*jp+gn*jn-kp*rp-kn*rn)-tdiff
    assert np.max(abs(known-check))<1.e-8
    M=np.stack([information(x,s,c,m,K,la,sine=h) for h in (None,2.)],axis=1)
    targets,total,ceiling=slow_limit(M)
    all_methods=[]
    for name,pts in hypotheses(x,s,c,m,K,la):
        assert np.max(abs(pts[:,0]-s))<1.e-14
        evidence=np.concatenate([e0,stats(frame,pts[:,1:],c[:,None,:])],axis=1)
        mp,mn=mu(evidence)
        bp,bn=(ap-mp)*rp,(an-mn)*rn
        dp,dn=(kp-mp)*rp,(kn-mn)*rn
        delta=.5*(dp+dn)
        after=common+.5*(bp+bn)
        assert np.max(abs(after-known-delta))<1.e-8
        raw=K*(known**2-after**2)
        pure=K*delta**2
        cross=-2.*K*common*delta
        paired=.5*K*(bp-bn)*(dp-dn)
        reduced=pure+cross+paired
        post=softmax(evidence[:,:,0],axis=1)
        diff=(AMP/3.)*(evidence[:,:,1]-np.sum(post*evidence[:,:,1],axis=1,keepdims=True))
        J=directions(np.sum(null_coeff[:,None,:]/pts**2,axis=-1))
        null=np.sum((K*post*diff**2)[:,:,None]*J**2,axis=1)
        residual=K*(delta-diff[:,0:1]*J[:,0])**2
        shift=K*np.sum(post*np.sum((pts-s[:,None,:])**2,axis=-1),axis=1)
        one=np.all(pts[:,1]==s,axis=1).astype(float)
        both=lambda y:np.broadcast_to(y[:,None],(n,2))
        target=targets[name]
        out=(raw,reduced,pure,null,target,residual,
             raw-reduced,reduced-null,null-target,
             both(shift),both(upper),known**2,after**2,total,ceiling,known,delta,
             both(one),cross,paired)
        assert len(out)==len(FIELDS)
        all_methods.append(np.stack(out,axis=-1))
    values=np.stack(all_methods,axis=1)
    assert np.isfinite(values).all()
    return values


def study(i,reps,base):
    K,m,j=TESTS[i]
    la=(.004/np.sqrt(K),.03,1.)[j]
    batch=max(2,min(BATCH,32768//K))
    key=base+i*5000 if base==KEY else base+i*20
    n=reps*BATCH
    groups=[]
    for k,start in enumerate(range(0,n,batch)):
        shift=3*k
        if base==KEY:assert shift+2<5000
        groups.append(compute(K,m,la,min(batch,n-start),key+shift))
    z=np.concatenate(groups).reshape(reps,BATCH,len(METHODS),2,len(FIELDS))
    rows=[]
    for r,v in enumerate(z.mean(axis=1)):
        for h,name in enumerate(METHODS):
            for f,feat in enumerate(('intercept','sine')):
                row=dict(i=i,K=K,m=m,level=j,la=la,seed=key,step=batch,
                         block=r,samples=BATCH,method=name,feature=feat)
                row.update(dict(zip(FIELDS,v[h,f])))
                rows.append(row)
    return rows


def summary():
    blocks=[]
    for worker in (0,1):blocks+=table('gramaudit_sigma_trial_'+str(worker))
    assert len(blocks)==len(TESTS)*REPEAT*len(METHODS)*2
    rows=[]
    for i in range(len(TESTS)):
        d=[v for v in blocks if int(v['i'])==i]
        for feat in ('intercept','sine'):
            for name in METHODS:
                part=[v for v in d if v['method']==name and v['feature']==feat]
                assert len(part)==REPEAT and sorted(int(v['block'])for v in part)==list(range(REPEAT))
                row={k:v for k,v in part[0].items() if k not in (*FIELDS,'block','samples')}
                row.update(blocks=REPEAT,n=BATCH*REPEAT)
                for field in FIELDS:
                    x=np.array([float(v[field])for v in part])
                    row[field]=x.mean()
                    row[field+'_se']=x.std(ddof=1)/np.sqrt(len(x))
                row['var0']=row['known']-row['gradient']**2
                row['var1']=row['after']-(row['gradient']+row['inner'])**2
                row['fraction']=row['reduced']/float(row['K'])/row['var0']
                rows.append(row)
    save('gramaudit_sigma_trial',rows)
    print(len(rows),flush=True)


def main(worker):
    rows=[]
    tic=time.perf_counter()
    pilot=worker=='pilot'
    for i,case in enumerate(TESTS):
        if pilot and i not in (0,5,6,13,17,20):continue
        if not pilot and i%2!=int(worker):continue
        data=study(i,1 if pilot else REPEAT,PILOT if pilot else KEY)
        rows+=data
        save('gramaudit_sigma_trial_'+worker,rows)
        print(i,case,round(time.perf_counter()-tic,1),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:main(sys.argv[1])
