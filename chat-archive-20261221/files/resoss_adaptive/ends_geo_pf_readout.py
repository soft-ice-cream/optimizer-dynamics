"""Independent training and testing of six identical small readouts."""
from common import np,time,save,table,ci,sys
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from scipy.stats import ttest_1samp
from paired_stats import adjust
import ends_geo_pf_map as transport
import ends_geo_pf_static as static
import ends_geo_pf_smooth as smooth
import ends_geo_bound_refine as readout
from ends_geo_bound_moments import coefficients,correction
from ends_geo_bound import gain,reward
from ends_geo_dev import DESIGN

NAMES=('hard','direct','causal','map','static','smooth')
PRIMARY=('smooth128','smooth512','vs_hard4','vs_direct4','vs_causal4',
         'vs_map','vs_static','guard_vs_causal4','gap_gain_causal','gap_gain_static')

def data(i,n,seed,train):
    m,K,c=DESIGN[i];tau=c/K
    start=time.perf_counter()
    d=draws(n,K,m,seed)
    rng=np.random.default_rng(seed+1)
    y,M,v,_=transport.anchor(d,m,tau,rng,'prior')
    sign=v['s'];h=v['slots'];x=v['x']
    assert (M==1.).all()
    t1=time.perf_counter()
    f,X=readout.inputs(y,m,tau)
    t2=time.perf_counter()
    t=dict(draw=t1-start,features=t2-t1)
    teachers=dict(hard=sign)
    configs=[('smooth',smooth,dict(sweeps=2,local=True))]
    if train:
        # Exact physical-coordinate posterior. Independent of the initial
        # transport matrix and any Y-dependent Gaussian guides.
        raw=d[:9]+(np.zeros_like(d[9]),)
        pred=simulate(raw,m,-sign*AMP,tau)[0]
        E=np.sum(abs((y-pred)/d[6][:,None,:])**2,axis=(1,2))
        E0=np.sum(d[9]**2,axis=(1,2,3))
        teachers['direct']=np.tanh(.25*sign*(E-E0))
        t3=time.perf_counter()
        p=transport.dual.paired(y,h,x,d[7],d[8],sign,m,tau)
        teachers['causal']=np.tanh(p['odd'])
        t4=time.perf_counter()
        t.update(direct=t3-t2,causal=t4-t3)
        configs=[('map',transport,{}),('static',static,dict(schedule=smooth.FULL))]+configs
    t['chart']=0.
    for name,mod,options in configs:
        teachers[name]=np.empty(n)
        t[name]=0.
    for k in range(0,n,64):
        sl=slice(k,min(k+64,n))
        tic=time.perf_counter()
        state=transport.chart.prepare(y[sl],m,tau)
        truth={a:b[sl]for a,b in v.items()}
        t['chart']+=time.perf_counter()-tic
        for name,mod,options in configs:
            tic=time.perf_counter()
            teachers[name][sl]=mod.particles(state,rng,truth=truth,**options)['label']
            t[name]+=time.perf_counter()-tic
    if train:
        for name in NAMES:
            elapsed=t['draw']+t['features']+t.get(name,0.)
            if name in ('map','static','smooth'):elapsed+=t['chart']
            t['total_'+name]=elapsed
    return f,X,teachers,{k:1.e6*v/n for k,v in t.items()}

def fit(f,X,r):
    beta=readout.fit(f,X,r,np.ones(len(f)))
    s,a,_=coefficients(f)
    A=(X.T*a)@X
    reg=.05*np.diag(A)+1.e-4*np.dot(a,s*s)+1.e-14
    G=np.linalg.inv(A+np.diag(reg))
    B=(X.T*((r-s)*a)**2)@X
    delta=np.trace(A@G@B@G)
    gamma=float(np.clip(1.-delta/(beta@A@beta+1.e-20),0.,1.))
    return beta,gamma

def replicate(i,u,development=False):
    m,K,c=DESIGN[i]
    seed=(3008600000+100*i if development else 3040000000+100000*i+100*u)
    a,X,t,costs=data(i,512,seed,True)
    f,Z,b,evaluation=data(i,512,seed+20,False)
    test=b['smooth'];hard=b['hard']
    out=dict(i=i,m=m,K=K,c=c,u=u,seed=seed)
    for key,v in costs.items():out['us_'+key]=v
    if len(t)!=len(NAMES):raise ArithmeticError('Incomplete labels.')
    for name in NAMES:
        y=t[name]
        out['gap_'+name]=np.mean(gain(y)-reward(a,y))
        out['mse_'+name]=np.mean((y-np.tanh(a))**2)
        if name!='hard':out['diag_'+name]=np.mean((y-t['hard'])*y)
        for n in (128,512):
            beta,gamma=fit(a[:n],X[:n],y[:n])
            key=name+str(n)
            out['shrink_'+key]=gamma
            for tag,scale in (('',1.),('guard_',gamma)):
                psi,new=readout.apply(f,Z,beta*scale)
                change=reward(new,test)-reward(f,test)
                cert,actual=correction(f,test,psi)
                if max(np.max(abs(actual-new)),np.max(cert-change))>1.e-9:
                    raise ArithmeticError('Invalid deployment certificate.')
                out[tag+key]=change.mean()
                out['certificate_'+tag+key]=cert.mean()
                out['hardtest_'+tag+key]=np.mean(reward(new,hard)-reward(f,hard))
    for name in ('hard','direct','causal'):
        out['vs_'+name+'4']=out['smooth128']-out[name+'512']
    for name in ('map','static'):
        out['vs_'+name]=out['smooth128']-out[name+'128']
    out['guard_vs_causal4']=out['guard_smooth128']-out['guard_causal512']
    # Keep the raw widths for every teacher and store primary differences
    # with separate names so no raw estimate is lost.
    for name in ('causal','static'):
        out['gap_gain_'+name]=out['gap_'+name]-out['gap_smooth']
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Invalid metric.')
    return out

def check():
    for i in (0,5,9,12):
        row=replicate(i,0,development=True)
        print('check',i,*[float('%.4g'%row[k])for k in PRIMARY],flush=True)

def run(start=0,stop=18):
    if not 0<=start<stop<=len(DESIGN):raise ValueError('Bad design range.')
    for i in range(start,stop):
        t0=time.perf_counter()
        rows=[]
        for u in range(32):
            rows.append(replicate(i,u))
            if (u+1)%4==0:save(f'ends_geo_pf_readout_{i}',rows)
        def display(k):
            x=np.array([q[k]for q in rows])
            return '%.3g/%.2g'%(x.mean(),x.std(ddof=1)/np.sqrt(len(x)))
        print(i,*DESIGN[i],round(time.perf_counter()-t0,1),
              *[display(k)for k in PRIMARY],flush=True)
    if stop==len(DESIGN):report()

def report():
    estimates=[];tests=[];seeds=set()
    keys=tuple('diag_'+name for name in NAMES if name!='hard')
    for i,(m,K,c)in enumerate(DESIGN):
        rows=table(f'ends_geo_pf_readout_{i}')
        assert len(rows)==32
        for j,x in enumerate(rows):
            assert (int(x['i']),int(x['m']),int(x['K']),float(x['c']),int(x['u']))==(i,m,K,c,j)
            seed=3040000000+i*100000+j*100
            assert int(x['seed'])==seed
            for offset in (0,1,20,21):
                assert seed+offset not in seeds
                seeds.add(seed+offset)
        for k in list(rows[0])[6:]:
            v=np.array([float(t[k])for t in rows])
            assert np.isfinite(v).all()
            mu,lo,hi=ci(v)
            se=v.std(ddof=1)/np.sqrt(len(v))
            row=dict(i=i,m=m,K=K,c=c,key=k,mean=mu,se=se,lo=lo,hi=hi,
                     n=len(v),wins=int(np.sum(v>0.)))
            estimates.append(row)
            if k in PRIMARY+keys:
                tests.append(dict(**row,p=ttest_1samp(v,0.).pvalue,primary=1,holm=0.,
                                  family='primary' if k in PRIMARY else 'diagnostic'))
    for family,group in (('primary',PRIMARY),('diagnostic',keys)):
        subset=[x for x in tests if x['family']==family]
        assert adjust(subset)==len(group)*len(DESIGN)
        for k in group:
            ss=[q for q in subset if q['key']==k and q['holm']<.05]
            print(family,k,sum(q['mean']>0 for q in ss),sum(q['mean']<0 for q in ss))
    save('ends_geo_pf_readout_estimates',estimates)
    save('ends_geo_pf_readout_tests',tests)

if __name__=='__main__':{'check':check,'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
