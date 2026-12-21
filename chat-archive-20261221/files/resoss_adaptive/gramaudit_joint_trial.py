"""Post-training physical squared-risk gains for joint latent-scale reflections."""
from common import np,save,table,time,sys
from scipy.linalg import cho_factor,cho_solve
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from slowpair import mix,proxy,sphere,AMP
from slowpair_netgrid import digital
from gramaudit_orbit import posterior
from gramaudit_sigma_check import statics
from gramaudit_sigma_fit import init,student,select,matrix,gram,FEATS
from gramaudit_sigma_results import describe,holm
from gramaudit_joint import transforms,parity,LABELS

CASES=tuple((K,m,la)for K in (12,48)for m in (1,3)for la in (.03,1.,8.64))
MAIN=3180944000
PILOT=3180941000
REPEAT=24
BS=128
TRAIN=256
TEST=512


def sample(K,m,la,W,key,train):
    b=la/np.sqrt(K)
    n=BS
    d=draws(n,K,m,key)
    t=np.random.default_rng(key+1).uniform(-1.,1.,n)
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    jp,gp=student(yp,m,la,W)
    jn,gn=student(yn,m,la,W)
    data=dict(f=np.stack([jp,jn],axis=1),g=np.column_stack([gp,gn]),
              labels=np.column_stack([t,-t]))
    if not train:return data
    z=gaussian(d,m,la)[2]
    x,c=statics(d)
    up,un=proxy(x,z,t,m,la)
    rp=student(up,m,la,W)[0]
    rn=student(un,m,la,W)[0]
    raw=.5*((gp-t/b)[:,None]*jp+(gn+t/b)[:,None]*jn)
    data['pair']=raw
    obs,w,trend,_,r,R=mix.frame(z,m,la/K,x=x)
    candidates=sphere(t,np.random.default_rng(key+2))
    labels=np.column_stack([candidates,-candidates])
    prob=np.full_like(labels,1./6.)
    def grid(F,v,bits):
        return digital(F*d[3],v[:,None],c[:,3],bits)
    def q(s,g):
        e=mix.evidence(obs,w,trend,R,r,s**2,g)
        u,v=posterior(e,t,labels,prob,b*AMP)
        return raw-.5*((u-t)[:,None]*rp+(v+t)[:,None]*rn)/b
    s1,F1,v1=transforms(d)
    for bits in (6,7):
        arr=[]
        for i in range(0,8,2):
            g=grid(F1 if i&2 else d[2],v1 if i&4 else d[5][:,0],bits)
            arr.append(q(d[6],g))
            arr.append(q(s1,g))
        data['z'+str(2**bits)]=np.stack(arr,axis=1)
    s2,F2,v2=transforms(d,np.random.default_rng(key+3))
    data['ind']=q(s2,grid(F2,v2,6))
    return data


def assemble(K,m,la,W,key,train):
    start=0 if train else 20
    n=TRAIN if train else TEST
    z=[sample(K,m,la,W,key+start+5*j,train)for j in range(n//BS)]
    return {k:np.concatenate([v[k]for v in z])for k in z[0]}


def solve(train,test,b):
    p=parity()
    n=len(train['f'])
    M=matrix(train['f'])[0]
    B=cho_solve(cho_factor(M),np.eye(len(M)))
    G=gram(test['f'])
    H=B@G@B
    prior=b*test['g']
    Z=test['f'].reshape(-1,len(M))
    y=test['labels']
    def risk(q):
        v=-(B@q.mean(0))
        pred=prior+b*(Z@v).reshape(y.shape)
        return np.mean((pred-y)**2)
    def norm(q):
        x=q.reshape(-1,len(M))
        return b*b/(n*n)*np.sum(x*(x@H),axis=1).reshape(q.shape[:-1]).sum(0)
    row=dict(prior=np.mean((prior-y)**2),pair=risk(train['pair']))
    for size in ('64','128'):
        q=train['z'+size]
        coeff=(p@q)/8.
        avg=coeff[:,0]
        power=norm(coeff[:,1:])
        gain=(p[:,1:]<0.)@power
        total=power.sum()
        assert np.min(power)>=-1.e-15
        assert abs(gain.sum()/7.-4.*total/7.)<1.e-10*(1.+total)
        # The direct half-difference identity independently tests all-flip gain.
        chk=norm(.5*(q[:,:4]-q[:,7:3:-1])).mean()
        assert abs(chk-gain[-1])<1.e-10*(1.+total)
        row['orbit'+size]=risk(avg)
        row['known'+size]=row['orbit'+size]+total
        row['total'+size]=total
        row['actual'+size]=risk(q[:,0])
        if size=='64':
            cont=.5*(norm(avg-train['ind'])+total)
            row['continuous']=cont
            row['iid']=.5*cont
            row['random']=4.*total/7.
            gpow=np.mean(np.sum(coeff[:,1:]**2,axis=2),axis=0)
            grad=(p[:,1:]<0.)@gpow
            row['var0']=np.var(avg,axis=0,ddof=1).sum()+gpow.sum()
            for j,label in enumerate(LABELS[1:],1):
                row['gain_'+label]=gain[j]
                row['power_'+label]=power[j-1]
                row['gradient_'+label]=grad[j]
            row['actual_S']=risk(.5*(q[:,0]+q[:,1]))
            row['actual_SHV']=risk(.5*(q[:,0]+q[:,7]))
    row['adv_sensor']=row['gain_SHV']-row['gain_S']
    row['adv_iid']=row['gain_SHV']-row['iid']
    row['adv_den']=row['known128']-row['known64']+row['gain_SHV']
    row['direct_sensor']=row['actual_S']-row['actual_SHV']
    row['direct_iid']=risk(.5*(train['z64'][:,0]+train['ind']))-row['actual_SHV']
    row['direct_den']=row['actual128']-row['actual_SHV']
    assert all(np.isfinite(v)for v in row.values())
    return row


def one(i,j,pilot=False):
    K,m,la=CASES[i]
    key=PILOT+i*160 if pilot else MAIN+i*2700+j*100
    W=init(key+80)
    train=assemble(K,m,la,W,key,True)
    test=assemble(K,m,la,W,key,False)
    out=[]
    for feat,index in FEATS.items():
        r=solve(select(train,index),select(test,index),la/np.sqrt(K))
        out.append(dict(i=i,K=K,m=m,la=la,seed=key,feature=feat,rep=j,n=TRAIN,test=TEST,**r))
    return out


def run(worker):
    rows=[]
    tic=time.perf_counter()
    pilot=worker=='pilot'
    for i in range(len(CASES)):
        if pilot and i not in (0,2,4,7,9,11):continue
        if not pilot and i%2!=int(worker):continue
        for j in range(1 if pilot else REPEAT):
            rows+=one(i,j,pilot)
            if (j+1)%8==0 or pilot:
                save('gramaudit_joint_trial_'+worker,rows)
                print(i,j,round(time.perf_counter()-tic,1),flush=True)


def summary():
    data=table('gramaudit_joint_trial_0')+table('gramaudit_joint_trial_1')
    assert len(data)==len(CASES)*REPEAT*len(FEATS)
    rows=[]
    tests=[]
    for i,(K,m,la)in enumerate(CASES):
        for feat in FEATS:
            z=[r for r in data if int(r['i'])==i and r['feature']==feat]
            assert sorted(int(r['rep'])for r in z)==list(range(REPEAT))
            assert all(int(r['seed'])==MAIN+i*2700+int(r['rep'])*100 for r in z)
            col=lambda key:np.array([float(t[key])for t in z])
            meta=dict(i=i,K=K,m=m,la=la,feature=feat,reps=REPEAT,n=TRAIN,test=TEST)
            row=dict(meta)
            for k in list(z[0])[list(z[0]).index('prior'):]:
                v=col(k)
                row[k]=v.mean()
                row[k+'_se']=v.std(ddof=1)/np.sqrt(REPEAT)
            row['fraction']=row['gain_SHV']/row['known64']
            row['sensor_fraction']=row['gain_S']/row['known64']
            row['orbit_fraction']=row['gain_SHV']/row['total64']
            row['gradient_fraction']=row['gradient_SHV']/row['var0']
            row['sensor_gradient_fraction']=row['gradient_S']/row['var0']
            rows.append(row)
            for k in ('sensor','iid','den'):
                fam='main' if k=='sensor' else 'other'
                u=col('adv_'+k)
                d=col('direct_'+k)
                tests.append(dict(**meta,family=fam,baseline=k,**describe(u),
                                  relative=u.mean()/(row['known64']-row['gain_SHV']+u.mean()),
                                  direct=d.mean(),direct_se=d.std(ddof=1)/np.sqrt(REPEAT)))
    for fam,n in (('main',24),('other',48)):
        h=[r for r in tests if r['family']==fam]
        assert len(h)==n
        for key in ('p_t','p_sign'):holm(h,key)
        print(fam,sum(r['p_t_holm']<.05 and r['gain']>0. for r in h),
              sum(r['p_t_holm']<.05 and r['gain']<0. for r in h))
    save('gramaudit_joint_trial',rows)
    save('gramaudit_joint_tests',tests)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
