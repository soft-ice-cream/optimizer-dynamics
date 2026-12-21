"""Post hoc numerical checks on extreme errors. Never replaces the primary run."""
from markov_study import *
from markov_periodic import kalman,matrices
from markov_eval import signed
def rerun(n,r,T):
    v=load(scorepath(n,r,T))
    a=weights(n,r)
    keys=list(v['keys']);F=list(v['fields'])
    raw=v['values'];tv=raw[:,:,F.index('tv')]
    t,x=sample(seed(n,r)+10000+T,TEST,T)
    assert np.array_equal(t,v['t'])
    rows=[]
    for name in ('N','O','G','R','A','P','I','I0','OF','NF','B','F4','L4'):
        k=keys.index(name)
        ids=np.argsort(-tv[:,k])[:4 if name=='N'else 2]
        for j in ids:
            q=prepared(x[j],t[j],order=16,stop=10.,span=.85,tail=True,extra=False)
            z=coefficients(*evaluate(q['t'],a[name]))@q['natural']
            w=measure(q,z)
            p=raw[j,k]
            dkl=abs(w['kl']-p[F.index('kl')]);dtv=w['tv']-p[F.index('tv')]
            trace={'n':n,'r':r,'T':T,'key':name,'i':j,'theta1':t[j,0],'theta2':t[j,1],
                   'state':np.max(abs(x[j])),'orig':tv[j,k],'fine':w['tv'],'dtv':dtv,
                   'kl':w['kl'],'dkl':dkl,'logerr':abs(w['gain']-p[F.index('gain')]),
                   'again':'','again_kl':'','diff_full':'','signed':''}
            if (name=='N'and j==ids[0])or abs(dtv)>.01 or dkl>.25:
                b=prepared(x[j],t[j],order=25,stop=11.,span=1.12,tail=True,extra=False)
                z=coefficients(*evaluate(b['t'],a[name]))@b['natural']
                y=measure(b,z)
                trace['again']=y['tv'];trace['again_kl']=y['kl']
                small=signed(prepared(x[j],t[j],order=9,extra=False))
                alt=coefficients(*evaluate(small['t'],a[name]))@small['natural']
                trace['signed']=abs(measure(small,alt)['tv']-tv[j,k])
                qid=np.linspace(0,len(z)-1,10,dtype=int)
                P,Q=evaluate(b['t'][qid],a[name])
                ll=[kalman(x[j],tuple(np.r_[M.ravel(),R[0,0],R[0,1],R[1,1]]),0.,0.)for M,R in zip(P,Q)]
                trace['diff_full']=np.max(abs(z[qid]-ll)/(1.+abs(z[qid])))
            rows.append(trace)
    return rows
def path(n,r):return ROOT/f'markov_stress_{n}_{r:02d}.csv'
def run(worker,total):
    for i,(n,r)in enumerate(CASES):
        if i%total!=worker or path(n,r).exists():continue
        start=time.perf_counter()
        rows=sum((rerun(n,r,T)for T in LENGTHS),[])
        print(n,r,len(rows),round(time.perf_counter()-start,2),max(abs(v['dtv'])for v in rows),flush=True)
        save(path(n,r).stem,rows)
def report():
    v=sum((table(path(n,r).stem)for n,r in CASES),[])
    save('markov_stress',v)
    for k in dict.fromkeys(x['key']for x in v):
        p=[d for d in v if d['key']==k]
        print(k,'n',len(p),'dtv log kl signed rel',
            *['%.3g'%max(abs(float(x[f]or 0.))for x in p)for f in ('dtv','logerr','dkl','signed','diff_full')],
            'again',max([abs(float(r['again'])-float(r['fine']))for r in p if r['again']]or[0.]))
if __name__=='__main__':
    if len(sys.argv)==1:report()
    else:run(*map(int,sys.argv[1:]))
