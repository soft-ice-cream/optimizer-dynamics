"""Fresh large-pool measurement of the remaining sensor-prior normal score.

For a single whitened step with four-sign control, the *expected* risk
improvement as a function of the number of simulated anchors is exactly
a cubic polynomial of population moments and inverse anchor count. Independent
indices estimate each product without fitting and testing on the same draw.
This is not a validation of the full inverse-Gram fit or of a neural network.
"""
from common import np,save,table,ROOT,sys,time
from scipy.stats import t as student
from gramaudit_cost import physical
from gramaudit_sensor_control import Sensor,signed
from gramaudit_sensor_prior import prior
from gramaudit_sensor_trial import SIGNS
from gram_sensor import law
from period_core import draws

SEED=3189950000
DESIGN=((1,12,.0003),(3,12,.0003),(1,512,.0003),(3,512,.0003))
BATCH=1024
PHYSICAL=(1024,4096,16384,65536,262144,1048576)


def seed(i,j):
    z=SEED+12000*i+3*j
    assert z+1<min(SEED+12000*(i+1),3190000000)
    return z


def chart(m,K,la):
    M,B=prior(K,m,la,80,16,16384)
    X,Y=prior(K,m,la,112,20,24576)
    old=np.linalg.solve(*law(K,m,la))
    v=np.linalg.solve(M,B)
    h,U=np.linalg.eigh(M)
    Q=(U/np.sqrt(h))@U.T
    J=(U*np.sqrt(h))@U.T
    norm=np.sqrt(v@B)
    old_shift=J@(old-v)/norm
    refine=np.linalg.norm(J@(np.linalg.solve(X,Y)-v))/norm
    return Q,v,norm,old_shift,refine


def block(m,K,la,key,n):
    d=draws(n,K,m,key)
    t=np.random.default_rng(key+1).uniform(-1.,1.,n)
    p=Sensor(d,m,la,t)
    A=0.
    B=0.
    X=0.
    Y=0.
    for z,e in SIGNS:
        S,T=physical(signed(d,z,e),m,K,la,t)
        P,V=p.moments(z,e)
        A=A+.25*(S-P)
        B=B+.25*(T-V)
        X=X+.25*S
        Y=Y+.25*T
    return A,B,X,Y


def stat(a):
    e,C,raw=a
    CE=(C@e[:,:,None]).squeeze(2)
    entries=dict(n=[len(e)],s=e.sum(0),S=(e.T@e).ravel(),M=C.sum(0).ravel(),
                 h=CE.sum(0),g=[np.sum(e*CE)],raw=raw.sum(0),raw2=(raw*raw).sum(0),
                 ctrl2=((raw-e)**2).sum(0))
    return {k+str(i):float(y)for k,x in entries.items()for i,y in enumerate(x)}


def one(i):
    m,K,la=DESIGN[i]
    Q,v,norm,x0,refine=chart(m,K,la)
    size=min(128,16384//K)
    count=128 if K==12 else 64
    assert BATCH%size==0
    path='gramaudit_sensor_budget_'+str(i)
    rows=table(path)if(ROOT/(path+'.csv')).exists()else []
    done={int(r['u'])for r in rows}
    assert len(done)==len(rows)
    start=time.perf_counter()
    for u in range(count):
        if u in done:continue
        values=[]
        off=BATCH//size
        for j in range(u*off,(u+1)*off):
            A,B,X,Y=block(m,K,la,seed(i,j),size)
            e=(B-A@v)@Q/norm
            C=Q@A@Q
            raw=(Y-X@v)@Q/norm
            values.append((e,C,raw))
        stats=stat(tuple(np.concatenate(q)for q in zip(*values)))
        assert all(np.isfinite(y)for y in stats.values())
        rows.append(dict(i=i,u=u,m=m,K=K,la=la,seed=seed(i,u*off),**stats))
        if (u+1)%4==0:
            save(path,rows)
            print(i,u,round(time.perf_counter()-start,1),flush=True)
    save(path,rows)


def functional(a,x0):
    get=lambda k,p:np.array([a[k+str(i)]for i in range(p)])
    n=a['n0']
    s=get('s',5)
    S=get('S',25).reshape(5,5)
    C=get('M',25).reshape(5,5)
    h=get('h',5)
    g=a['g0']
    z=np.sum(S*C)
    sq=(s@s-np.trace(S))/(n*(n-1.))
    cube=(s@C@s-2.*s@h-z+2.*g)/(n*(n-1.)*(n-2.))
    cross=(z-g)/(n*(n-1.))
    trace=np.trace(S)/n-sq+cross-cube
    gain=sq-cube
    old=x0@(x0+C@x0/n-2.*s/n)
    out=dict(score2=sq,cubic=cube,trace=trace,gain=gain,old=old)
    for budget in PHYSICAL:
        out['net'+str(budget)]=gain-4.*trace/budget
    return out


def direct_check():
    rng=np.random.default_rng(3189999000)
    n=9
    e=rng.normal(size=(n,5))
    m=rng.normal(size=(n,5,5))
    C=.25*(m+m.transpose(0,2,1))
    p=stat((e,C,e))
    q=functional(p,np.ones(5))
    sq=np.mean([e[i]@e[j]for i in range(n)for j in range(n)if i!=j])
    cube=np.mean([e[i]@C[j]@e[k]for i in range(n)for j in range(n)for k in range(n)
                  if len({i,j,k})==3])
    cross=np.mean([e[i]@C[j]@e[i]for i in range(n)for j in range(n)if i!=j])
    trace=np.sum(e*e)/n-sq+cross-cube
    err=max(abs(q['score2']-sq),abs(q['cubic']-cube),abs(q['trace']-trace))
    assert err<1.e-12
    print('direct',err,flush=True)


def summary():
    direct_check()
    rows=[]
    for i,(m,K,la)in enumerate(DESIGN):
        group=table('gramaudit_sensor_budget_'+str(i))
        b=len(group)
        assert b==(128 if K==12 else 64)
        for j,r in enumerate(group):
            assert int(r['u'])==j
            assert int(r['seed'])==seed(i,j*BATCH//min(128,16384//K))
        Q,v,norm,x0,refine=chart(m,K,la)
        d={k:np.array([float(q[k])for q in group])for k in group[0] if k not in ('i','u','K','m','la','seed')}
        total={k:float(x.sum())for k,x in d.items()}
        main=functional(total,x0)
        jack=[functional({k:total[k]-x[j]for k,x in d.items()},x0)for j in range(b)]
        batches=[functional({k:x[j]for k,x in d.items()},x0)for j in range(b)]
        target0=np.array([total['s'+str(j)] for j in range(5)])
        raw=np.array([total['raw'+str(j)]for j in range(5)])
        ctrl2=np.array([total['ctrl2'+str(j)]for j in range(5)])
        change=target0-raw
        z=np.max(abs(change)/np.sqrt(ctrl2-change*change/total['n0']))
        print('design',i,'gain',main['gain'],'trace',main['trace'],'refine',refine,'check',z,flush=True)
        for k,y in main.items():
            vj=np.array([r[k]for r in jack])
            vb=np.array([r[k]for r in batches])
            se=np.sqrt(b-1.)*vj.std(ddof=0)
            side=student.ppf(.975,b-1)*se
            row=dict(i=i,m=m,K=K,la=la,quantity=k,n_anchor=int(total['n0']),
                     estimate=y,jack_se=se,jack_lo=y-side,jack_hi=y+side,batches=b,
                     batch_mean=vb.mean(),batch_se=vb.std(ddof=1)/np.sqrt(b),refine=refine,
                     check=z,energy=norm*norm,absolute=y*norm*norm*(la**2/K))
            rows.append(row)
            if k in ('score2','cubic','gain','net1024','net65536'):
                print(k,y,se,vb.mean(),row['batch_se'],flush=True)
    save('gramaudit_sensor_budget_summary',rows)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    elif sys.argv[1]=='check':direct_check()
    else:
        worker=int(sys.argv[1])
        for i in range(worker,4,2):one(i)
