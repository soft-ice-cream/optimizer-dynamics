"""Fixed new-seed comparison of the sensor rank correction and even pairs."""
from common import np, time, save, table, ROOT, sys
from scipy.stats import t as student, binomtest
from gramaudit_aug import panel, law, corrected, solve

SEED=3183000000
DESIGN=tuple((m,K,la) for K,la in ((12,.0003),(512,.0003),(12,.1),(48,.1),(192,.1),(768,.1),
    (12,1.),(48,1.),(192,1.),(768,1.),(48,8.64)) for m in (1,3))+((2,192,.1),(2,192,1.))
RUNS=32
N=1024
BASE='single_adaptive'
PRIMARY=('single_nonlinear_adaptive','even_nonlinear_adaptive')
METHODS=(BASE,*PRIMARY,'analytic','single','single_nonlinear','single_rank_adaptive',
         'even_adaptive','even_rank_adaptive','even_nonlinear')
SIZES=(256,1024)


def seed(i,u,j):
    z=SEED+i*200000+u*4800+j*2000
    assert SEED<=z and z+400<3188000000
    return z


def one(m,K,la,key):
    d=panel(m,K,la,N,key,True)
    M,B=law(K,m,la)
    # Every method is trained only on its own readout pool. Its paired
    # validation moments are consumed by the opposite training fold.
    test=dict(primary=tuple(v.mean(0) for v in corrected(d,'even_nonlinear')),
              sensor=tuple(v.mean(0) for v in corrected(d,'single')),
              path=(d['S'].mean(0),d['T'].mean(0)),
              raw=(d['S'].mean(0),d['truth'].mean(0)))
    fits={}
    for n in SIZES:
        for name in METHODS:
            if name=='analytic':
                result=np.linalg.solve(M,B),0,np.linalg.eigvalsh(M)[0]
            else:
                result=solve(d,name,M,n)
            fits[(n,name)]=result
    return test,fits


def compare(i,u):
    m,K,la=DESIGN[i]
    start=time.perf_counter()
    runs=[one(m,K,la,seed(i,u,j)) for j in range(2)]
    M,B=law(K,m,la)
    M1,B1=law(K,m,la,36)
    bias=max(np.linalg.norm(M-M1)/np.linalg.norm(M1),np.linalg.norm(B-B1)/np.linalg.norm(B1))
    b=la/np.sqrt(K)
    rows=[]
    for n in SIZES:
        for name in METHODS:
            difference={}
            coefs=[]
            hits=[]
            mineig=[]
            for j in range(2):
                test=runs[1-j][0]
                fit=runs[j][1]
                base=fit[(n,BASE)][0]
                w,h,v=fit[(n,name)]
                coefs.append(w)
                hits.append(h)
                mineig.append(v)
                for r,(a,t) in test.items():
                    diff=(base-w)@(a@(base+w)-2.*t)
                    difference[r]=difference.get(r,0.)+.5*diff
            delta=coefs[0]-coefs[1]
            variance=.5*delta@(M@delta)
            row=dict(i=i,m=m,K=K,la=la,u=u,n=n,method=name,
                     seed_left=seed(i,u,0),seed_right=seed(i,u,1),
                     **difference,absolute=b*b*difference['primary'],variance=variance,
                     hit=sum(hits),eig=min(mineig),quadrature=bias,
                     elapsed_group=time.perf_counter()-start)
            assert all(np.isfinite(v) for k,v in row.items() if k!='method')
            rows.append(row)
    return rows


def run(worker,total):
    # Write a complete independently reproducible group after each split.
    if worker<0 or worker>=total:
        raise ValueError('bad shard')
    path='gramaudit_trial_'+str(total)+'_'+str(worker)
    rows=[]
    done=set()
    if (ROOT/(path+'.csv')).exists():
        rows=table(path)
        for r in rows:
            done.add((int(r['i']),int(r['u'])))
        assert len(rows)==len(done)*len(SIZES)*len(METHODS)
    start=time.perf_counter()
    for i in range(len(DESIGN)):
        for u in range(worker,RUNS,total):
            if (i,u) in done:
                continue
            vals=compare(i,u)
            rows.extend(vals)
            if len(rows)% (4*len(SIZES)*len(METHODS))==0 or u+total>=RUNS:
                save(path,rows)
                print(worker,i,u,round(time.perf_counter()-start,1),flush=True)
    save(path,rows)


def holm(p):
    p=np.asarray(p)
    order=p.argsort()
    v=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    out=p.copy()
    out[order]=v
    return out


def summary(total):
    rows=[]
    for worker in range(total):
        group=table('gramaudit_trial_'+str(total)+'_'+str(worker))
        for row in group:
            i,u=int(row['i']),int(row['u'])
            assert u%total==worker
            assert int(row['seed_left'])==seed(i,u,0) and int(row['seed_right'])==seed(i,u,1)
        rows+=group
    find={}
    for r in rows:
        key=int(r['i']),int(r['n']),r['method'],int(r['u'])
        assert key not in find
        find[key]=r
    assert len(find)==len(DESIGN)*len(SIZES)*len(METHODS)*RUNS
    result=[]
    for i,(m,K,la) in enumerate(DESIGN):
        for n in SIZES:
            for method in METHODS:
                def x(key,name=method):
                    return np.array([find[(i,n,name,u)][key] for u in range(RUNS)],float)
                v=x('primary')
                se=v.std(ddof=1)/np.sqrt(RUNS)
                ci=student.ppf(.975,RUNS-1)*se
                p=2.*student.sf(abs(v.mean())/se,RUNS-1) if se>0 else 1.
                wins=np.sum(v>0)
                pn=binomtest(int(wins),RUNS,.5).pvalue
                main=int(method in PRIMARY and n==N)
                vv=x('variance')
                ref=x('variance',BASE)
                ratio=vv.mean()/ref.mean()
                margin=student.ppf(.975,RUNS-1)*(vv-ratio*ref).std(ddof=1)/np.sqrt(RUNS)/ref.mean()
                r=dict(i=i,m=m,K=K,la=la,n=n,method=method,main=main,repeats=RUNS,positive=int(wins),
                       mean=v.mean(),median=np.median(v),lo=v.mean()-ci,hi=v.mean()+ci,
                       absolute=x('absolute').mean(),p=p,p_sign=pn,holm='',holm_sign='',
                       variance_ratio=ratio,var_lo=ratio-margin,var_hi=ratio+margin,
                       normalized_gain=v.mean()/ref.mean(),hit=x('hit').sum(),min_eig=x('eig').min(),
                       quadrature=x('quadrature').max())
                for name in ('sensor','path','raw'):
                    z=x(name)
                    r[name]=np.mean(z)
                    r[name+'_se']=z.std(ddof=1)/np.sqrt(RUNS)
                result.append(r)
    tests=[q for q in result if q['main']]
    assert len(tests)==len(DESIGN)*len(PRIMARY)
    for source,target in (('p','holm'),('p_sign','holm_sign')):
        a=holm([q[source] for q in tests])
        for x,y in zip(tests,a): x[target]=y
    save('gramaudit_trial_summary',result)
    save('gramaudit_trial_primary',tests)
    for method in PRIMARY:
        group=[q for q in tests if q['method']==method]
        for key in ('holm','holm_sign'):
            print(method,key,'significant',[(q['i'],np.sign(q['mean' if key=='holm' else 'median']))
                for q in group if q[key]<.05],flush=True)
    return result


if __name__=='__main__':
    if sys.argv[1]=='summary':
        summary(int(sys.argv[2]))
    else:
        run(int(sys.argv[1]),int(sys.argv[2]))
