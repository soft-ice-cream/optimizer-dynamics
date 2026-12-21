"""Independent sensor-prior stress test, separated from the main comparison.

Reference = the deterministic finite sensor prior with frozen process slope.
All learners use the same physical work. Test metrics are crossed by pool
and use the difference of risks, hence never require true posterior labels.
"""
from common import np, save, time, ROOT, sys, table
from period_core import draws
from scipy.stats import ttest_1samp, binomtest
from gramaudit_sensor_prior import prior
from gramaudit_sensor_control import Sensor,signed
from gramaudit_cost import physical,pair_controls
from gramaudit_aug import law,correction,pooled_scale,nonlinear_rank,Static,D0
from gram_fit import fit_cv,solve
from gram_safe import centered
from gramaudit_validation import holm

N=1024
RUNS=32
SEED=3189700000
DESIGN=tuple((m,K,la) for K,la in ((12,.0003),(512,.0003),(192,.1),(192,1.))
             for m in (1,3))
METHODS=('original','single_nonlinear','even_nonlinear','sensor_single','sensor_pair',
         'sensor_four','safe_pair','safe_four')
PRIMARY=('single_nonlinear','even_nonlinear','sensor_four')
SIGNS=((1,1),(-1,-1),(-1,1),(1,-1))


def seed(i,u,j):
    k=SEED+30000*i+700*u+300*j
    assert SEED<=k and k+200<3189950000
    return k


def panel(m,K,la,key,n=N):
    size=min(128,max(1,16384//K))
    groups={k:[]for k in ('single','even','first','pair','four')}
    baseline=[]
    for j,l in enumerate(range(0,n,size)):
        count=min(size,n-l)
        k=key+3*j
        d=draws(count,K,m,k)
        t=np.random.default_rng(k+1).uniform(-1.,1.,count)
        p=Sensor(d,m,la,t)
        model=Static(d,m,la)
        q=la*(2.*D0+(d[5]*abs(model.x))**2)/(6.*K**2)
        ca,cb=nonlinear_rank(model,d[6],q,pooled_scale(d))
        A,X,W,R=correction(d,m,la,t)
        A=A+ca
        W=W+cb
        vals=[]
        for ix,(a,b) in enumerate(SIGNS):
            needed=n if ix==0 else (n//2 if ix==1 else n//4)
            used=min(count,max(0,needed-l))
            if not used:break
            batch=signed(tuple(v[:used]for v in d),a,b)
            S,T=physical(batch,m,K,la,t[:used])
            L,G=p.moments(a,b)
            vals.append((S,T,S-L[:used],T-G[:used]))
            if ix==0:
                groups['single'].append((S,T,A,X,W,R))
                groups['first'].append((S-L,T-G))
                baseline.append((S,T))
            if ix==1:
                _,Y,_,U=pair_controls(tuple(v[:used]for v in d),m,la,t[:used])
                E,H=((x[:used]+y)*.5 for x,y in zip(vals[0][:2],vals[1][:2]))
                groups['even'].append((E,H,A[:used],Y,W[:used],U))
                groups['pair'].append(tuple(.5*(x[:used]+y)for x,y in zip(vals[0][2:],vals[1][2:])))
            if ix==3:
                groups['four'].append(tuple(sum(v[r][:used]for v in vals)*.25 for r in (2,3)))
    combine=lambda g:tuple(np.concatenate(q)for q in zip(*g))
    out={k:combine(v)for k,v in groups.items()}
    assert [len(out[k][0])for k in ('single','even','first','pair','four')]==[n,n//2,n,n//2,n//4]
    return out


def one(m,K,la,key,n=N):
    g=panel(m,K,la,key,n)
    M,B=prior(K,m,la)
    Mf,Bf=prior(K,m,la,80,16,16384)
    R,V=law(K,m,la)
    fits={'original':(np.linalg.solve(R,V),0,1.)}
    tests={}
    for source,name in (('single','single_nonlinear'),('even','even_nonlinear')):
        v,h,ev=fit_cv(*g[source],R,ridge=.002,prior=1.,cap=1.)[:3]
        fits[name]=(v,h,1.)
        if source=='even':
            S,T,A,X,W,P=g[source]
            tests['old']=((S-A-X).mean(0),(T-W-P).mean(0))
    tests['path']=tuple(a.mean(0)for a in g['single'][:2])
    for source,name in (('first','sensor_single'),('pair','sensor_pair'),('four','sensor_four')):
        A,T=g[source]
        S=A+M
        U=T+B
        v,h,ev=solve(S.mean(0),U.mean(0),M)
        fits[name]=(v,h,1.)
        if source in ('pair','four'):
            w,diagnostic=centered(S,U,M,B,.5,2.)
            fits['safe_'+source]=(w,diagnostic['hit'],diagnostic['rho'])
        tests[source]=(A.mean(0)+Mf,T.mean(0)+Bf)
    return fits,tests


def compare(i,u,n=N,pilot=False):
    m,K,la=DESIGN[i]
    command=lambda j:3189660000+4000*i+500*j if pilot else seed(i,u,j)
    start=time.perf_counter()
    runs=[one(m,K,la,command(j),n)for j in (0,1)]
    M,B=prior(K,m,la)
    v=np.linalg.solve(M,B)
    ref=np.linalg.solve(*prior(K,m,la,80,16,16384))
    qerr=np.linalg.norm(v-ref)/np.linalg.norm(ref)
    energy=v@B
    b2=la**2/K
    rows=[]
    for method in METHODS:
        scores={}
        values=[]
        hits=[]
        strengths=[]
        for j in (0,1):
            w,h,p=runs[j][0][method]
            values.append(w)
            hits.append(h)
            strengths.append(p)
            for tag,(Q,F) in runs[1-j][1].items():
                delta=(v-w)@(Q@(v+w)-2.*F)
                scores[tag]=scores.get(tag,0.)+.5*delta
        drift=values[0]-values[1]
        variance=.5*drift@(M@drift)
        row=dict(i=i,m=m,K=K,la=la,n=n,u=u,method=method,
                 seed0=command(0),seed1=command(1),**scores,
                 absolute=b2*scores['four'],variance=variance,
                 hits=sum(hits),rho=np.mean(strengths),energy=energy,qerr=qerr,
                 elapsed=time.perf_counter()-start)
        assert all(np.isfinite(v)for k,v in row.items()if k!='method')
        rows.append(row)
    return rows


def run(worker,total):
    filename=f'gramaudit_sensor_trial_{total}_{worker}'
    rows=table(filename)if(ROOT/(filename+'.csv')).exists()else []
    done={(int(r['i']),int(r['u']))for r in rows}
    assert len(done)*len(METHODS)==len(rows)
    start=time.perf_counter()
    for i in range(len(DESIGN)):
        for u in range(worker,RUNS,total):
            if (i,u)in done:continue
            rows+=compare(i,u)
            save(filename,rows)
            print(worker,i,u,round(time.perf_counter()-start,1),flush=True)


def summary(total):
    data={}
    for worker in range(total):
        for r in table(f'gramaudit_sensor_trial_{total}_{worker}'):
            i,u=int(r['i']),int(r['u'])
            assert worker==u%total
            for j in (0,1):
                assert seed(i,u,j)==int(r['seed'+str(j)])
            k=(i,u,r['method'])
            assert k not in data
            data[k]=r
    assert len(data)==len(DESIGN)*len(METHODS)*RUNS
    rows=[]
    for i,(m,K,la)in enumerate(DESIGN):
        for name in METHODS:
            def x(field,k=name):
                return np.array([float(data[i,u,k][field])for u in range(RUNS)])
            delta=x('four')
            mean=delta.mean()
            se=lambda z:z.std(ddof=1)/np.sqrt(len(z))
            wins=np.sum(delta>0.)
            zeros=np.sum(delta==0.)
            base=x('four','original')
            p=ttest_1samp(delta,0.).pvalue if se(delta)>0 else 1.
            ps=binomtest(int(wins),RUNS-int(zeros)).pvalue if zeros<RUNS else 1.
            row=dict(i=i,K=K,m=m,la=la,method=name,primary=int(i<4 and name in PRIMARY),
                     repeats=RUNS,wins=wins,zeros=zeros,mean=mean,se=se(delta),median=np.median(delta),
                     absolute=x('absolute').mean(),relative=mean/x('energy')[0],
                     vs_original=(delta-base).mean(),vs_original_se=se(delta-base),
                     variance=x('variance').mean(),hits=x('hits').sum(),rho=x('rho').mean(),
                     qerr=x('qerr').max(),p=p,ps=ps,holm='',holm_sign='')
            for tag in ('old','pair','first','path'):
                d=x(tag)
                row[tag]=d.mean()
                row[tag+'_se']=se(d)
                row[tag+'_z']=(d-delta).mean()/se(d-delta)if se(d-delta)>0. else 0.
            rows.append(row)
    tests=[r for r in rows if r['primary']==1]
    assert len(tests)==12
    for p,h in (('p','holm'),('ps','holm_sign')):
        for r,val in zip(tests,holm([r[p]for r in tests])):r[h]=val
    save('gramaudit_sensor_trial_summary',rows)
    save('gramaudit_sensor_trial_primary',tests)
    for r in tests:
        print(r['i'],r['method'],'wins',r['wins'],'score',r['mean'],'se',r['se'],
              'holm',r['holm'],'sign',r['holm_sign'],flush=True)


def pilot():
    rows=[]
    for i in (0,2,3,4,7):
        group=compare(i,0,256,True)
        print(i,[(r['method'],'%.3g'%r['four'])for r in group],flush=True)
        rows+=group
    save('gramaudit_sensor_pilot',rows)


if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='summary':summary(int(sys.argv[2]))
    else:run(int(sys.argv[1]),int(sys.argv[2]))
