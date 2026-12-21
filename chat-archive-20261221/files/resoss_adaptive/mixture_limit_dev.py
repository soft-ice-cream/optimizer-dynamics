"""Earlier exploratory sweeps retained for reproducing developer CSVs.

Outputs are separate from the held-out studies. In these pilot CSVs delta
means corrected minus original squared error, with a negative value better.
The later formal studies use a positive value for improvement instead.
"""
from common import np,save,time
from period_core import draws
import sys
import mixture_limit as g
import mixture_limit_precision as ps
import weak_posterior as wp
import origin_project as op

def block():
    import mixture_limit_block as mh
    rows=[]
    for ii,(K,c)in enumerate([(12,.1),(12,.36),(96,.01),(96,.1),(96,1.),(192,1.),(12,8.64),(48,.5),(12,.03),(12,1.44),(24,.01),(64,.2),(128,.2)]):
     base=1970010000+1000*ii
     m=3
     tau=c/K
     group=[]
     for j in range(16):
        s=base+j
        n=128
        d=draws(n,K,m,s)
        t=np.random.default_rng(s+50).uniform(-.8,.8,n)
        ts=time.perf_counter()
        y,L=op.labels(d,m,t,tau)
        t0=time.perf_counter()
        b=mh.proposal(d,y,m,t,s+100,tau,pool=16)
        t1=time.perf_counter()
        q=g.predict(y,m,tau)
        f=g.predict(y,m,tau,flag='linear')
        w=wp.observable(y,m,tau)
        h=g.predict(y,m,tau,polar=True,instant=False)
        z=g.predict(y,m,tau,estimator='band')
        L=L['origin']
        assert max(abs(w-f))<1.e-8
        row=dict(K=K,c=c,n=n,seed=s,orig=t0-ts,extra_t=t1-t0,accept=b['accept'].mean(),outside=b['outside'].mean(),beta=b['beta'].mean(),
             power=(L*L).mean(),G=(2*L*q-q*q).mean(),lin=(2*L*w-w*w).mean(),polar=(2*L*h-h*h).mean(),
             band=(2*L*z-z*z).mean(),post=(2*L*b['pool_mean']-b['pool_mean']**2).mean())
        for k in ('delta','barker','naive_delta','metropolis'):
           v=b[k];row[k]=np.mean(v*(2.*(L-q)+v));row[k+'_direct']=np.mean(v*(2*L+v));row[k+'_var']=np.mean(v*v)
        row['unit']=np.mean((b['barker']+b['extra'])*(2.*(L-q)+b['barker']+b['extra']))
        group.append(row)
     rows.extend(group)
     save('mixture_limit_dev',rows)
     for k in ('orig','extra_t','accept','outside','beta','G','lin','polar','band','post','delta','barker','naive_delta','metropolis','unit'):
        v=np.array([r[k]for r in group]);v=v if k in ('orig','extra_t','accept','outside','beta')else v/np.mean([r['power']for r in group])
        print(k,round(v.mean(),5),round(v.std(ddof=1)/4.,5),end=' ')
     print(K,c,flush=True)

def sensor():
    import mixture_limit_sensor as mh
    rows=[]
    for ii,(K,c)in enumerate([(12,.01),(12,.03),(12,.1),(12,.36),(12,.001),(12,.0001),(24,.03),(48,.03),(96,.01),(96,.1),(12,1.)]):
     base=1975200000+1000*ii
     m=3
     tau=c/K
     group=[]
     for j in range(16):
        s=base+j
        n=256
        d=draws(n,K,m,s)
        t=np.random.default_rng(s+50).uniform(-.8,.8,n)
        ts=time.perf_counter()
        y,L=op.labels(d,m,t,tau)
        t0=time.perf_counter()
        b=mh.proposal(d,y,m,t,s+100,tau,pool=16)
        t1=time.perf_counter()
        q=g.predict(y,m,tau)
        L=L['origin']
        row=dict(K=K,c=c,n=n,seed=s,orig=t0-ts,extra_t=t1-t0,accept=b['accept'].mean(),outside=b['outside'].mean(),beta=b['beta'].mean(),
             power=(L*L).mean(),G=(2*L*q-q*q).mean(),post=(2*L*b['pool_mean']-b['pool_mean']**2).mean(),ess=b['ess'].mean())
        for k in ('delta','barker','naive_delta'):
           v=b[k];row[k]=np.mean(v*(2.*(L-q)+v));row[k+'_direct']=np.mean(v*(2*L+v));row[k+'_var']=np.mean(v*v)
        row['unit']=np.mean((b['barker']+b['extra'])*(2.*(L-q)+b['barker']+b['extra']))
        group.append(row)
     rows.extend(group)
     save('mixture_limit_sensor_dev',rows)
     for k in ('accept','beta','ess','G','post','delta','barker','naive_delta','unit'):
        v=np.array([r[k]for r in group]);v=v if k in ('accept','outside','beta','ess')else v/np.mean([r['power']for r in group])
        print(k,round(v.mean(),5),round(v.std(ddof=1)/4.,5),end=' ')
     print(K,c,flush=True)

def precision():
    import mixture_limit_block as mh
    rows=[]
    for ii,(K,c)in enumerate([(12,.01),(12,.03),(12,.1),(12,.36),(12,.001),(12,.0001),(24,.03),(48,.03),(96,.01),(96,.1),(12,1.),(12,8.64)]):
     base=1975300000+1000*ii
     m=3
     tau=c/K
     group=[]
     for j in range(16):
        s=base+j
        n=256
        d=draws(n,K,m,s)
        t=np.random.default_rng(s+50).uniform(-.8,.8,n)
        ts=time.perf_counter()
        y,L=op.labels(d,m,t,tau)
        t0=time.perf_counter()
        b=mh.proposal(d,y,m,t,s+100,tau,pool=16)
        t1=time.perf_counter()
        v=ps.correction(d,y,m,t,tau)
        t2=time.perf_counter()
        g0=ps.correction(d,y,m,t,tau,visible=True)
        q=g.predict(y,m,tau)
        L=L['origin']
        row=dict(K=K,c=c,n=n,seed=s,orig=t0-ts,extra_t=t1-t0,prec_t=t2-t1,power=(L*L).mean(),G=(2*L*q-q*q).mean())
        for k,h in [('mh',b['delta']),('precision',v),('visible',g0),('both',v+b['delta'])]:
           row[k]=np.mean(h*(2.*(L-q)+h));row[k+'_direct']=np.mean(h*(2*L+h));row[k+'_var']=np.mean(h*h)
        group.append(row)
     rows.extend(group)
     save('mixture_limit_precision_dev',rows)
     for k in ('orig','prec_t','G','mh','precision','visible','both','precision_var'):
        v=np.array([r[k]for r in group]);v=v if k in ('orig','prec_t')else v/np.mean([r['power']for r in group])
        print(k,round(v.mean(),5),round(v.std(ddof=1)/4.,5),end=' ')
     print(K,c,flush=True)

def rotating():
    rows=[]
    for ii,(K,c)in enumerate([(12,.01),(12,.03),(12,.1),(12,.36),(12,1.),(12,8.64),(12,.001),(24,.03),(48,.1),(96,.1),(96,1.)]):
     for m in (3,1):
        base=1975400000+1000*ii+m*20000
        tau=c/K
        group=[]
        for j in range(16):
            s=base+j
            n=256
            d=draws(n,K,m,s)
            t=np.random.default_rng(s+50).uniform(-.8,.8,n)
            ts=time.perf_counter()
            y,L=op.labels(d,m,t,tau)
            t0=time.perf_counter()
            v=ps.correction(d,y,m,t,tau,visible=True)
            t1=time.perf_counter()
            f=ps.estimate(d,y,m,t,tau,clean=True,details=True)
            t2=time.perf_counter()
            u=ps.estimate(d,y,m,t,tau,clean=False)
            q=g.predict(y,m,tau,polar=True,instant=False)
            L=L['origin']
            row=dict(K=K,c=c,m=m,n=n,seed=s,orig=t0-ts,prec_t=t1-t0,rot_t=t2-t1,power=(L*L).mean(),G=(2*L*q-q*q).mean())
            a=tau*(m*d[5][:,0])**2
            w=f['delta'];ch=f['channel']
            for k,h in [('static',v),('measured',u),('clean',w),('shrink',w/(1.+a)),('shrink2',w/(1.+a*a)),
                     ('flux',(ch/(1.+f['fluctuation']**2)).sum(1)),('hybrid',.5*(v+w)/(1.+a))]:
                row[k]=np.mean(h*(2.*(L-q)+h));row[k+'_var']=np.mean(h*h)
            group.append(row)
        rows.extend(group)
        save('mixture_limit_rotating_dev',rows)
        print(m,K,c,end=' ')
        for k in ('G','static','measured','clean','shrink','shrink2','flux','hybrid','clean_var'):
            v=np.array([r[k]for r in group])/np.mean([r['power']for r in group])
            print(k,round(v.mean(),5),round(v.std(ddof=1)/4.,5),end=' ')
        print('',flush=True)

if __name__=='__main__':
    cases=dict(block=block,sensor=sensor,precision=precision,rotating=rotating)
    for case in sys.argv[1:] or cases:
        cases[case]()
