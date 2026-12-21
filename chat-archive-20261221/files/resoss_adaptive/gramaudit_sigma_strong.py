"""Independent comparison at matched counts of hidden-covariance likelihoods.

The cost match applies to a method in isolation. Additional exchangeable
sensor samples reduce noise of variance diagnostics; they are not supplied
to the two-node method. No neural weights are learned in this experiment.
"""
from common import np,save,table,time,sys
from scipy.stats import t as student,binomtest
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from slowpair import mix,proxy,sphere,AMP
from slowpair_netgrid import digital
from slowpair_head import observation
from slowpair_rates import vector
from gramaudit_orbit import posterior,six
from gramaudit_sigma_check import statics
from gramaudit_sigma_rb import sensor_energy,reflected_sigma,precision_quantile


MAIN=3180750000
PILOT=3180741000
INIT=3180749991
CASES=tuple((K,m,la)for K in (12,48,192,768) for m in (1,3)for la in (.03,1.))
BS=64
REPEAT=32
FEATURES=dict(slope=slice(0,1),local=slice(0,4),network=slice(4,None))
PAIRS=(('main','k128','a64'),('secondary','k64','a32'),('secondary','a64','ja64'))


def neural(y,m,la):
    p,c=observation(y,m,la)
    # Same hidden initialization as slowpair_fit.init, kept fixed in all cells.
    rng=np.random.default_rng(INIT)
    scale=np.sqrt(3./c.shape[1])
    w=rng.uniform(-scale,scale,(c.shape[1],16))
    r=rng.uniform(-.25,.25,(1,16))
    h=np.column_stack([np.tanh(c@w+r),np.ones(len(y))])
    j=(p[:,:,None]*h[:,None,:]).reshape(len(y),-1)
    assert j.shape==(len(y),204)
    return p.sum(1),j


def features(y,m,la,b,real):
    v=vector(y,m)
    g,j=neural(y,m,la)
    a=np.column_stack([v,j])
    if not real:return a
    q=AMP*mix.predict(y,m,la/y.shape[1],thermal=4,clock=6)/(3.*b)
    f=np.column_stack([v*q[:,None],j*g[:,None]])
    return a,f


def evaluate(i,rep,base):
    K,m,la=CASES[i]
    b=la/np.sqrt(K)
    seed=base+i*(2500 if base==MAIN else 200)+rep*8
    n=BS
    d=draws(n,K,m,seed)
    x,c=statics(d)
    t=np.random.default_rng(seed+1).uniform(-1.,1.,n)
    z=gaussian(d,m,la)[2]
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    up,un=proxy(x,z,t,m,la)
    jp,fp=features(yp,m,la,b,True)
    jn,fn=features(yn,m,la,b,True)
    rp=features(up,m,la,b,False)
    rn=features(un,m,la,b,False)
    raw=.5*(fp+fn-(t/b)[:,None]*(jp-jn))
    frame=mix.frame(z,m,la/K,x=x)
    obs,w,trend,_,r,R=frame
    E=sensor_energy(d)
    s=d[6]
    a=reflected_sigma(s,E,K)
    v=precision_quantile(np.random.default_rng(seed+2).uniform(size=s.shape),E,K)
    u=reflected_sigma(v,E,K)
    genuine=(s,a,v,u)
    cand=sphere(t,np.random.default_rng(seed+3))
    labels=np.column_stack([cand,-cand])
    prob=np.full_like(labels,1./6.)
    high=six(t)
    allz={}
    for j in (5,6,7):
        nodes=digital(c[:,:2],d[5],c[:,3],j)
        z0=[]
        z1=[]
        for sigma in (genuine if j==6 else genuine[:2]):
            e=mix.evidence(obs,w,trend,R,r,sigma**2,nodes)
            for (a0,p0),store in [((labels,prob),z0),(high,z1)]:
                if j!=6 and store is z1:continue
                mu,nu=posterior(e,t,a0,p0,b*AMP)
                control=.5*((mu-t)[:,None]*rp+(nu+t)[:,None]*rn)/b
                store.append(raw-control)
        allz[str(2**j)]=np.stack(z0)
        if j==6:allz['j64']=np.stack(z1)
    rows=[]
    for feat,k in FEATURES.items():
        def cov(v,w=None):
            if w is None:w=v
            return np.sum((v-v.mean(0))*(w-w.mean(0)))/(n-1.)
        q=raw[:,k]
        row=dict(i=i,block=rep,n=n,seed=seed,m=m,la=la,K=K,feature=feat,raw=cov(q))
        for label,info in allz.items():
            vec=info[:,:,k]
            anti=.5*(vec[::2]+vec[1::2])
            suffix=label.lstrip('j')
            pre='j' if label.startswith('j')else ''
            known=np.mean([cov(z)for z in vec])
            reflect=np.mean([cov(z)for z in anti])
            tp=pre+'k'+suffix
            ta=pre+'a'+suffix
            row[tp]=known
            row[ta]=reflect
            gain=np.mean([cov(z)for z in .5*(vec[::2]-vec[1::2])])
            assert abs((known-reflect)-gain)<1.e-9*(1.+known)
            if len(vec)==4:
                full=cov(anti[0],anti[1])
                row[pre+'f64']=full
                row[pre+'iid64']=.5*(cov(.5*(vec[0]+vec[2]))+cov(.5*(vec[1]+vec[3])))
                gap=.5*cov(anti[0]-anti[1])
                assert gap>=0. and abs((reflect-full)-gap)<1.e-9*(1.+reflect)
        assert all(np.isfinite(y)for k0,y in row.items()if k0!='feature')
        rows.append(row)
    return rows


def holm(rows,field):
    order=sorted(range(len(rows)),key=lambda k:rows[k][field])
    prev=0.
    for j,i in enumerate(order):
        prev=max(prev,min(1.,(len(rows)-j)*rows[i][field]))
        rows[i][field+'_holm']=prev


def summary():
    data=table('gramaudit_sigma_strong_0')+table('gramaudit_sigma_strong_1')
    assert len(data)==len(CASES)*REPEAT*len(FEATURES)
    rows=[]
    tests=[]
    for i,(K,m,la) in enumerate(CASES):
        for feature in FEATURES:
            d=[q for q in data if int(q['i'])==i and q['feature']==feature]
            assert sorted(int(y['block'])for y in d)==list(range(REPEAT))
            meta=dict(i=i,K=K,m=m,la=la,feature=feature,blocks=REPEAT,n=BS*REPEAT)
            a=dict(meta)
            values={}
            for key in list(d[0])[list(d[0]).index('raw'):]:
                g=np.array([float(y[key])for y in d])
                a[key]=g.mean()
                a[key+'_se']=g.std(ddof=1)/np.sqrt(len(g))
                values[key]=g
            a['rel']=a['k64']/a['raw']
            a['reduction']=1.-a['a64']/a['k64']
            a['efficiency']=(a['k64']-a['a64'])/(a['k64']-a['f64'])
            a['jac_reduction']=1.-a['ja64']/a['jk64']
            a['jac_efficiency']=(a['jk64']-a['ja64'])/(a['jk64']-a['jf64'])
            a['full_gap']=a['a64']-a['f64']
            rows.append(a)
            for family,u,v in PAIRS:
                diff=values[u]-values[v]
                z=diff.mean()
                se=diff.std(ddof=1)/np.sqrt(len(diff))
                good=int(np.sum(diff>0.))
                bad=int(np.sum(diff<0.))
                sign=binomtest(good,good+bad).pvalue if good+bad else 1.
                d0=len(diff)-1
                width=student.ppf(.975,d0)*se
                p=2.*student.sf(abs(z)/se,d0) if se else float(z==0.)
                tests.append(dict(**meta,family=family,base=u,candidate=v,
                                  gain=z,lower=z-width,upper=z+width,relative=z/a[u],
                                  wins=good,losses=bad,t=p,sign=sign))
    for group,count in (('main',48),('secondary',96)):
        H=[z for z in tests if z['family']==group]
        assert len(H)==count
        for key in ('t','sign'):
            holm(H,key)
            signs=[x['gain'] if key=='t' else x['wins']-x['losses'] for x in H]
            print(group,key,sum(x[key+'_holm']<.05 and u>0. for x,u in zip(H,signs)),
                  sum(x[key+'_holm']<.05 and u<0. for x,u in zip(H,signs)),flush=True)
    save('gramaudit_sigma_strong',rows)
    save('gramaudit_sigma_strong_tests',tests)


def main(worker):
    pilot=worker=='pilot'
    rows=[]
    tic=time.perf_counter()
    for i,case in enumerate(CASES):
        if pilot and i not in (0,3,6,9,13,15):continue
        if not pilot and i%2!=int(worker):continue
        for r in range(1 if pilot else REPEAT):
            rows+=evaluate(i,r,PILOT if pilot else MAIN)
        save('gramaudit_sigma_strong_'+worker,rows)
        print(i,case,round(time.perf_counter()-tic,1),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:main(sys.argv[1])
