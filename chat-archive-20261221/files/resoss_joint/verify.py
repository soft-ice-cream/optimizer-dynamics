"""Offline checks for prediction prefixes, retained statistics and statistical tests."""
from analysis_joint import *
from scipy.integrate import quad
from scipy.stats import norm
from trigger import triggered
from broad import apply_broad

def check(a,b,tol=1.e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=1.e-8,equal_nan=True)
def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def load(name):return json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
def tail(x):
    if not len(x):return np.nan
    q=np.quantile(x,.99,method='higher')
    return q+100*np.maximum(0.,x-q).mean()

def calibration():
    blobs={k:stats(k) for k in ('cal','altcal')}
    scales=load('scales')
    caps={}
    for r in rows('calibration'):
        name,pol=r['method'],r['policy']
        v=blobs[r['split']][name]
        arr=[]
        for col,p,t in [('moderate',.05,.02),('severe',.01,.10)]:
            k=int(r['rank1' if col=='moderate' else 'rank2'])
            g=float(r[col])
            if k:
                assert binom.cdf(k-1,len(v),p)<=float(r['alpha'])<binom.cdf(k,len(v),p)
                assert ((v[:,0]*g*g-2*v[:,1]*g)>t+1.e-12).sum()<=k-1
                if g<1:
                    assert ((v[:,0]*(g+1.e-9)**2-2*v[:,1]*(g+1.e-9))>t).sum()>=k
            arr.append(g)
        g=float(r['empirical'])
        if pol in ('both','robust'):
            q=tail(g*g*v[:,0]-2*g*v[:,1])
            assert q<=.100000001
            if g<1:check(q,.1)
        caps.setdefault((name,pol),[]).append(min(*arr,g))
    for k in caps:check(min(caps[k]),scales[k[0]][k[1]])
    print('PASS all ranks, scale maximality and fractional empirical CVaR')
def tables():
    src={k:stats(k) for k in ('test','shift')}
    for r in rows('summary')+rows('groups'):
        data=src[r['split']]
        v=data[r['method']]
        if 'group' in r:
            v=v[(data['pos']==float(r['value'])) if r['group']=='pos' else (data['mirror']==(r['value']=='True'))]
        j=1 if r['target']=='observed' else 3
        g=float(r['scale'])
        e=g*g*v[:,0]-2*g*v[:,j];b=v[:,j+1]
        check([float(r[k]) for k in ('mse','gain','moderate','severe','cvar','worse')],
           [(b+e).mean(),-100*e.mean()/b.mean(),(e>.02+1.e-12).mean(),(e>.1+1.e-12).mean(),tail(e),(e>1e-10).mean()])
    print('PASS main tables and all position and switching subgroups')

def samples():
    f=stats('samples')
    test=stats('test')
    a,pre,p=f['a'],f['pre'],f['pos']
    for n in METHODS:
        v=test[n][f['ix']]
        b=f['physical' if n.startswith('physical') else 'history']
        d=f[n]
        for j,y in [(1,f['y']),(3,f['clean'])]:
            check(np.mean((y-b-d)**2,1),v[:,j+1]+v[:,0]-2*v[:,j])
        if n in NETS or n.startswith('blend'):
            check(reconstruct(a,pre,p,n,'full'),b+d,4.e-6)
    for n in ['joint273','blend273','certified']:
        y=reconstruct(a,pre,p,n)
        for t in [1,24,63,95]:
            check(reconstruct(a[:,:N+t],pre,p,n),y[:,:t],5.e-6)
    for name,method,g in [('trigger_samples',triggered,load('trigger')['conditional']['gamma']),
                  ('wide_example0',apply_broad,load('broad')['gamma']),('wide_example1',apply_broad,load('broad')['gamma'])]:
        f=stats(name)
        a,pre,p=f['a'],f['pre'],f['pos']
        u=f['d' if 'trigger' in name else 'u']
        b=f['b']
        y=method(a,pre,p)
        check(y,b+g*u,4.e-6)
        assert (np.mean(u**2,1)<=.25+1.e-12).all()
        assert (np.maximum((b+u)**2-b**2,0.).mean(1)<=.4+1.e-12).all()
        for t in [1,8,32,49,90]:
            check(method(a[:,:N+t],pre,p),y[:,:t],4.e-6)
    print('PASS archived predictions, energy bounds and causal sample prefixes')
def rigorous():
    # Numerically integrate the Gaussian excess, independently of the Mills ratio formula.
    sd=np.sqrt(1+(.12*1.9)**2)
    remainder=quad(lambda z:2*(z*z-4.2**2)*norm.pdf(z,scale=sd),4.2,np.inf,epsabs=1e-15)[0]*.5/4.2
    check(remainder,load('certificate')['unscaled_remainder'],1e-13)
    records=[
        ('certificate_steps',stats('bound_stats')['v'],'basic',.025,load('certificate')['gamma']),
        ('steps_conditional',stats('trigger_cal')['v'],'active',.025,load('trigger')['conditional']['gamma']),
        ('steps_aggregate',stats('trigger_cal')['v'],'all',.025,load('trigger')['aggregate']['gamma'])]
    for i in range(2):records.append(('wide_steps',stats('wide_cal'+str(i))['v'],str(i),.0125,load('broad')['gamma']))
    for name,v,mode,level,g in records:
        rates=rows(name)
        if mode in ('0','1'):rates=[z for z in rates if z['population']==mode]
        a,r=v[:,:2].T
        active=a>0
        assert a.max()<=.25+1.e-11 and len(a)==65536
        assert len(rates)==min(1000,int(round(1000*g))+1)
        for i,s in enumerate(rates,1):
            gamma=i/1000
            check(float(s['gamma']),gamma)
            x=gamma*(gamma*a-2*r)
            threshold=.02 if mode=='basic' else 0.
            n=len(a) if mode=='basic' else int(active.sum())
            c=int((x>threshold).sum())
            assert c==int(s['count' if mode=='basic' else 'errors'])
            L=max(0.,4.6*gamma-.02)
            z=np.minimum(np.maximum(x-.02,0.),L)
            adj=gamma*remainder
            if mode in ('basic','all'):
                den=L-.0008+adj
                num=z-.0008+adj
            else:
                den=max(.0008,L+adj)
                num=z-.0008*active+adj
            e=np.log(1-.95*num/den).sum() if den>0 else 1.e6
            check(e,float(s['log_e']),1e-6)
            ok=binom.cdf(c,n,.05)<=level and e>=-np.log(level)
            if gamma<=g:assert ok
            elif mode not in ('0','1'):assert not ok
            if mode in ('0','1'):assert ok==(s['accepted']=='True')
    if load('broad')['gamma']<1:assert any(r['accepted']=='False' for r in rows('wide_steps')[-2:])
    assert load('initial/trigger')['conditional']['gamma']==0
    print('PASS integrated Gaussian tail, all sequential tests, initial failure and selected scales')
def extra():
    for key in ('trigger','wide_summary'):
        for row in rows(key):
            if key=='trigger':
                k=row['method']
                m={'tail_single':'tail','joint_both':'joint','previous':'plain','same_scale':'plain'}.get(k,'v')
                z=stats('trigger_'+row['split'])[m]
            else:
                z=stats('wide_test'+row['population'])['v']
                z=z[:,5:] if row['method']=='earlier' else z[:,:5]
            g=float(row['gamma'])
            a,r,b=z[:,:3].T
            active=(a>0)&(g>0)
            x=g*g*a-2*g*r
            assert int(active.sum())==int(row['active'])
            assert int((x>0).sum())==int(row['any_errors'])
            check([float(row[k]) for k in ('mse','gain','cvar','cvar_active')],
                 [(x+b).mean(),-100*x.mean()/b.mean(),tail(x),tail(x[active])])
    print('PASS active denominators, error counts, MSE and CVaR across new independent tests')

def per_step():
    for row in rows('time_metrics'):
        v=stats('steps_'+row['target']+row['population'])['v']
        a,h,z,b,prefix=v.T
        on=a>0
        assert int(row['points'])==int(a.sum()) and int(row['point_errors'])==int(h.sum())
        check([float(row[k]) for k in ('rate_points','any_prefix','rate_active','active_cvar','gain_all','gain_active')],
           [h.sum()/a.sum(),prefix[on].mean(),(z[on]>0).mean(),tail(z[on]),-100*z.mean()/b.mean(),-100*z[on].mean()/b[on].mean()])
        if row['target']=='observed':
            t=stats('wide_test'+row['population'])['v']
            g=load('broad')['gamma']
            check(z,g*(g*t[:,0]-2*t[:,1]))
    print('PASS time-step, prefix and whole-gap diagnostics')

if __name__=='__main__':
    calibration()
    tables()
    samples()
    rigorous()
    extra()
    per_step()
