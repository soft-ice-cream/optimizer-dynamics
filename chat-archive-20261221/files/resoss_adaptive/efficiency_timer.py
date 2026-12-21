"""Paired single-thread wall and process timing by stage in two warmed runtimes.
Physical caches are checksums/reference material, not included in the timed code.
"""
from efficiency_study import *
from statistics import median
RUNTIME=['local','hard','hard4','hard8','rb4','teacher','prior','all1','all','fm8','fcflow','linear','linHard4','direct']
def design(key):
    n=SPECS[key][2]
    return {'local':'fc','hard':'plain','hard4':'plain','hard8':'plain','rb4':'raw','teacher':'teacher',
             'prior':'fc_basic','all1':'all','all':'all','fm8':'plain','fcflow':'fc_flow','linear':'fc',
             'linHard4':'plain','direct':'fc'}[key],n
def schedule():
    # Each method has each position exactly once in every frequency ratio.
    for u in range(len(RUNTIME)):
        for m in np.random.default_rng(1759000000+u).permutation([1,2,3]).tolist():
            keys=np.random.default_rng(1759010000+m).permutation(RUNTIME)
            for pos,key in enumerate(np.roll(keys,u).tolist()):
                yield m,u,pos,key
def check_block(d,ref,n):
    v=0.
    for k,x in d.items():
        if k in ('amp','seed','m'):continue
        if k=='y':
            for name,t in x.items():v=max(v,float(abs(t-ref['y'][name][:n]).max()))
        else:v=max(v,float(abs(x-ref[k][:n]).max()))
    if v>1.e-7:raise ArithmeticError('Bad physics stage')
    return v
def check_fit(d,ref):
    p=0.
    for k in ('w0','w1','w2','b0','b1','b2','b'):
        if k in d:p=max(p,float(abs(d[k]-ref[k]).max()))
    if p>1.e-5:raise ArithmeticError('Training mismatch')
    return p
def run(phase):
    path='efficiency_time_'+phase
    rows=[]
    meta=dict(phase=phase,python=sys.version,numpy=np.__version__,threads=os.environ['OMP_NUM_THREADS'])
    if phase=='prepare':
        import efficiency_data as ed
        import numba
        meta['numba']=numba.__version__
        for k in RUNTIME:
            op,n=design(k)
            _=ed.build(256,2,1759020000,op)
    elif phase=='fit':
        import torch
        torch.set_num_threads(1)
        meta['torch']=str(torch.__version__)
        d=read_data(src(1,0))
        for k in ('local','linear','fcflow','fm8'):_=algorithm(d,SPECS[k],seed(1,0)+5000)
    else:raise KeyError(phase)
    record(path+'_env',meta)
    for m,u,pos,k in schedule():
        s=seed(m,u)
        if pos==0:
            data=read_data(src(m,u))
            ref=load(models(m,u))
        op,n=design(k)
        t=time.perf_counter_ns()
        a=time.process_time_ns()
        if phase=='prepare':x=ed.build(n,m,s,op)
        else:x=algorithm(data,SPECS[k],s+5000)
        cpu=(time.process_time_ns()-a)*1.e-9
        wall=(time.perf_counter_ns()-t)*1.e-9
        error=check_block(x,data,n)if phase=='prepare'else check_fit(x,ref[k])
        del x
        rows.append(dict(m=m,u=u,position=pos,seed=s,key=k,n=n,mode=op,wall=wall,cpu=cpu,error=error))
        if pos==len(RUNTIME)-1:
            save(path,rows);print(phase,u,m,len(rows),flush=True)
def report_time():
    rows=[]
    for left,right in zip(table('efficiency_time_prepare'),table('efficiency_time_fit'),strict=True):
        assert all(left[k]==right[k]for k in ('m','u','key','position','seed'))
        a,b=float(left['wall']),float(right['wall'])
        cpu=float(left['cpu'])+float(right['cpu'])
        rows.append(dict(m=int(left['m']),u=int(left['u']),key=left['key'],n=int(left['n']),
                         prepare=a,fit=b,wall=a+b,cpu=cpu))
    assert len(rows)==len(RUNTIME)**2*3
    agg=[]
    for m in (1,2,3):
        for k in RUNTIME:
            z=[s for s in rows if s['m']==m and s['key']==k]
            ref=[s for s in rows if s['m']==m and s['key']=='local']
            assert [r['u']for r in z]==list(range(len(RUNTIME)))
            assert [r['u']for r in z]==[r['u']for r in ref]
            t={field:np.array([q[field]for q in z])for field in ('wall','cpu','prepare','fit')}
            t['relative']=t['wall']/np.array([q['wall']for q in ref])
            t['cpu_relative']=t['cpu']/np.array([q['cpu']for q in ref])
            v=dict(m=m,key=k,n=z[0]['n'])
            for field,w in t.items():
                q=np.quantile(w,[.25,.5,.75])
                v.update({field:q[1],field+'_q1':q[0],field+'_q3':q[2]})
            agg.append(v)
            print(m,k,*[round(v[f],4)for f in ('wall','cpu','relative','cpu_relative')])
    save('efficiency_time_pairs',rows);save('efficiency_time_summary',agg)
if __name__=='__main__':
    if sys.argv[1]=='report':report_time()
    else:run(sys.argv[1])
