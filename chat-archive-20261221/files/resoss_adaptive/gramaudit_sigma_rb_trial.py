"""Rao-Blackwell reanalysis of the *same* 30 microstep trial cells.

Given a realized measurement error, all candidate standard deviations lead
to identical true and proxy inputs. Only the conditional posterior label
of the known-sigma solver changes. This yields nonnegative variance
differences without subtracting the two large raw second moments.
"""
from common import np,save,table,time,sys
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from readrisk_core import feature
from slowpair import mix,proxy
from gramaudit_orbit import four,posterior
from gramaudit_sigma import AMP
from gramaudit_sigma_check import statics,stats
from gramaudit_sigma_trial import TESTS,METHODS,KEY,BATCH,REPEAT,directions,hypotheses
from gramaudit_sigma_rb import sensor_energy,reflected_sigma,precision_quantile,candidate_weights

PILOT=3180504200
EXTRA=('reflect','reflect4','iid2','full')
FIELDS=('rb','direct','conditional','rb_minus_direct','shift','scaled_gap',
        'total','source','mean0','raw','direct_replay','strict','square')


def recover(K,m,la,n,seed):
    b=la/np.sqrt(K)
    d=draws(n,K,m,seed)
    x,c=statics(d)
    s=d[6]
    E=sensor_energy(d)
    t=np.random.default_rng(seed+1).uniform(-1.,1.,n)
    z=gaussian(d,m,la)[2]
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    up,un=proxy(x,z,t,m,la)
    frame=mix.frame(z,m,la/K,x=x)
    def f(y):
        g=((AMP/3.)*feature(y,m)[:,0])[:,None]
        j=directions(g[:,0])
        return g,j
    gp,jp=f(yp)
    gn,jn=f(yn)
    ap,rp=f(up)
    an,rn=f(un)
    common=.5*((gp*jp-ap*rp)+(gn*jn-an*rn))-(.5*t/b)[:,None]*((jp-jn)-(rp-rn))
    a,p=four(t)
    def conditional(e):
        return tuple((v/b)[:,None]for v in posterior(e,t,a,p,AMP*b))
    def separate(e):
        h=e.shape[1]
        args=[np.repeat(v,h,axis=0)for v in (t,a,p)]
        mu=posterior(e.reshape(-1,1,3),*args,AMP*b)
        return tuple(v.reshape(n,h,1)/b for v in mu)
    e0=stats(frame,s[:,None,:],c[:,None,:])
    kp,kn=conditional(e0)
    old=common+.5*((ap-kp)*rp+(an-kn)*rn)
    def evidence(pts):
        assert np.max(abs(pts[:,0]-s))<1.e-14
        return np.concatenate([e0,stats(frame,pts[:,1:],c[:,None,:])],axis=1)
    def contribution(e):
        u,v=separate(e)
        plus=(kp[:,None,:]-u)*rp[:,None,:]
        minus=(kn[:,None,:]-v)*rn[:,None,:]
        h=.5*(plus+minus)
        assert np.max(abs(h[:,0]))<1.e-8
        return plus,minus,h
    # First exchangeable pair contains the true anchor. The second pair is
    # independent of the first conditional on the full scaled errors.
    alt=reflected_sigma(s,E,K)
    other=precision_quantile(np.random.default_rng(seed+2).uniform(size=s.shape),E,K)
    mirror=reflected_sigma(other,E,K)
    q0=s.copy()
    q1=s.copy()
    q0[:,0]=alt[:,0]
    q1[:,1]=alt[:,1]
    u0=other.copy()
    u1=other.copy()
    u0[:,0]=mirror[:,0]
    u1[:,1]=mirror[:,1]
    points=np.stack([s,alt,other,mirror,q0,q1,u0,u1],axis=1)
    q=contribution(evidence(points))[2]
    h=.5*(q[:,0]+q[:,1])
    hm=.5*(q[:,2]+q[:,3])
    dual=.5*(q[:,4]+q[:,5])
    dualm=.5*(q[:,6]+q[:,7])
    m4=.5*(h+dual)
    m4m=.5*(hm+dualm)
    anchor_gain=.25*K*(q[:,0]-q[:,1])**2
    anti_gain=.25*K*np.mean((q[:,::2]-q[:,1::2])**2,axis=1)
    quad_gain=anti_gain+.125*K*((h-dual)**2+(hm-dualm)**2)
    full=quad_gain+.5*K*(m4-m4m)**2
    rows=[]
    for name,pts in hypotheses(x,s,c,m,K,la):
        e=evidence(pts)
        p0,p1,change=contribution(e)
        mp,mn=conditional(e)
        bp,bn=(ap-mp)*rp,(an-mn)*rn
        dp,dn=(kp-mp)*rp,(kn-mn)*rn
        du=.5*(dp+dn)
        w=candidate_weights(E,K,pts)[:,:,None]
        mean=lambda v:np.sum(w*v,axis=1)
        avg=mean(change)
        gain=K*mean((change-avg[:,None,:])**2)
        direct=gain+K*(avg-du)*(2.*old+avg+du)
        # Conditional average of the previous single-branch centered statistic.
        delta=du[:,None,:]-change
        anti=dp-dn-mean(p0-p1)
        reduced=K*(mean(delta**2)-2.*common*mean(delta)+.5*(bp-bn)*anti)
        raw=K*(old**2-(old+avg)**2)
        replay=K*(old**2-(old+du)**2)
        rows.append((gain,direct,reduced,gain-reduced,avg,full-gain,
                     full,old**2,old,raw,replay,anchor_gain,K*avg**2))
    # Reuse a second independent conditional draw to estimate the exact
    # full posterior gain. The anchor-based raw estimator remains separate.
    def store(gain,shift):
        raw=K*(old**2-(old+shift)**2)
        rows.append((gain,gain,gain,np.zeros_like(gain),shift,full-gain,
                     full,old**2,old,raw,raw,anchor_gain,K*shift**2))
    store(anti_gain,h)
    store(quad_gain,m4)
    store(.25*K*(q[:,0]-q[:,2])**2,.5*(q[:,0]+q[:,2]))
    # No empirical full-posterior learner is constructed. The unused
    # diagnostics in this row are removed when writing output.
    store(full,np.zeros_like(full))
    out=np.stack([np.stack(v,axis=-1)for v in rows],axis=1)
    assert np.isfinite(out).all() and out[:,:,:,0].min()>=0.
    return out


def study(i,pilot):
    K,m,j=TESTS[i]
    la=(.004/np.sqrt(K),.03,1.)[j]
    batch=max(2,min(BATCH,32768//K))
    key=PILOT+i*60 if pilot else KEY+i*5000
    reps=1 if pilot else REPEAT
    groups=[]
    n=reps*BATCH
    for k,start in enumerate(range(0,n,batch)):
        shift=3*k
        assert shift+2<(60 if pilot else 5000)
        groups.append(recover(K,m,la,min(batch,n-start),key+shift))
    z=np.concatenate(groups).reshape(reps,BATCH,len(METHODS+EXTRA),2,len(FIELDS))
    rows=[]
    for r,v in enumerate(z.mean(axis=1)):
        for h,name in enumerate(METHODS+EXTRA):
            for f,feat in enumerate(('intercept','sine')):
                row=dict(i=i,K=K,m=m,level=j,la=la,seed=key,step=batch,
                         block=r,samples=BATCH,method=name,feature=feat)
                row.update(dict(zip(FIELDS,v[h,f])))
                if name=='full':
                    for k0 in ('raw','direct_replay','shift','square'):row[k0]=''
                rows.append(row)
    return rows


def summary():
    blocks=[]
    previous={}
    for worker in (0,1):
        blocks+=table('gramaudit_sigma_rb_trial_'+str(worker))
        for z in table('gramaudit_sigma_trial_'+str(worker)):
            previous[tuple(z[x]for x in ('i','feature','method','block'))]=z
    assert len(blocks)==len(TESTS)*REPEAT*len(METHODS+EXTRA)*2
    rows=[]
    maxerr=0.
    for i in range(len(TESTS)):
        d=[v for v in blocks if int(v['i'])==i]
        for feat in ('intercept','sine'):
            for name in METHODS+EXTRA:
                part=[v for v in d if v['method']==name and v['feature']==feat]
                assert len(part)==REPEAT and sorted(int(v['block'])for v in part)==list(range(REPEAT))
                row={k:v for k,v in part[0].items()if k not in (*FIELDS,'block','samples')}
                row.update(blocks=REPEAT,n=BATCH*REPEAT)
                if name in METHODS:
                    for v in part:
                        ref=previous[tuple(v[x]for x in ('i','feature','method','block'))]
                        for f,g in (('source','known'),('mean0','gradient'),('direct_replay','raw')):
                            maxerr=max(maxerr,abs(float(v[f])-float(ref[g]))/(1.+abs(float(ref[g]))))
                for field in FIELDS:
                    if part[0][field]=='':
                        row[field]=row[field+'_se']=''
                        continue
                    x=np.array([float(v[field])for v in part])
                    row[field]=x.mean()
                    row[field+'_se']=x.std(ddof=1)/np.sqrt(len(x))
                row['var0']=row['source']-row['mean0']**2
                row['fraction']=row['rb']/float(row['K'])/row['var0']
                row['efficiency']=row['rb']/row['total']
                rows.append(row)
    assert maxerr<1.e-8,maxerr
    save('gramaudit_sigma_rb_trial',rows)
    save('gramaudit_sigma_rb_replay',[dict(rows=len(previous),maxerr=maxerr)])
    print(len(rows),maxerr,flush=True)


def main(worker):
    rows=[]
    tic=time.perf_counter()
    pilot=worker=='pilot'
    for i,case in enumerate(TESTS):
        if pilot and i not in (0,5,6,13,17,20,28):continue
        if not pilot and i%2!=int(worker):continue
        data=study(i,pilot)
        rows+=data
        save('gramaudit_sigma_rb_trial_'+worker,rows)
        print(i,case,round(time.perf_counter()-tic,1),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:main(sys.argv[1])
