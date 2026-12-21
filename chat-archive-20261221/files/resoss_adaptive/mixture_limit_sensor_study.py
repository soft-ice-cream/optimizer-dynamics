"""Independent sensor-control tests. Includes the long-window countercase."""
from common import *
from period_core import draws
import mixture_limit_block as mh
import mixture_limit_sensor as joint
import mixture_limit_precision as pr
from mixture_limit import predict
import origin_project as op
from weak_posterior import supervised
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
DESIGN=[(12,c)for c in (.0003,.01,.03,.1,.36,1.,8.64)]+[(48,.1),(96,.1)]
MAIN=('sensor_minus_base','combined_minus_base','combined_minus_mh','combined_minus_aug','moment')
def block(i,m,u):
    K,c=DESIGN[i]
    n=256;tau=c/K
    seed=1976000000+i*200000+m*50000+100*u
    start=time.perf_counter()
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+10).uniform(-.8,.8,n)
    tb=time.perf_counter()
    y,old=op.labels(d,m,t,tau)
    tm=time.perf_counter()
    h=mh.proposal(d,y,m,t,seed+20,tau)
    ta=time.perf_counter()
    s=pr.control(d,y,m,t,tau)
    ts=time.perf_counter()
    a=joint.proposal(d,y,m,t,seed+30,tau)
    te=time.perf_counter()
    G=predict(y,m,tau)
    L=old['origin']
    v=h['delta']
    r=a['delta']
    z=v+s
    T=supervised(t/.8,L,h['frozen_null'])
    C=T+(.8/3.)*z
    F=.8*G/3.
    e=np.exp(-.25*tau*d[5][:,1]**2)
    sq=lambda x:float((x*x).mean())
    gain=lambda x:float(-np.mean(x*(2.*(L-G)+x)))
    vals=dict(i=i,m=m,K=K,c=c,tau=tau,u=u,n=n,seed=seed,
       sensor_minus_base=gain(s),combined_minus_base=gain(z),combined_minus_mh=gain(z)-gain(v),
       combined_minus_aug=gain(z)-gain(r),moment=sq(T-F)-sq(C-F),mh_minus_base=gain(v),
       aug_minus_base=gain(r),unscaled_minus_base=gain(s/e),second=sq(L),second_c=sq(L+z),
       gap=sq(L-G),moment2=sq(T),moment2_c=sq(C),moment_gap=sq(T-F),
       raw_s=sq(L)-sq(L+s),raw_c=sq(L)-sq(L+z),raw_mean=sq(T)-sq(C),
       cross_delta=2.*float((s*v).mean()),accept=h['accept'].mean(),accept_aug=a['accept'].mean(),
       outside=h['outside'].mean(),outside_aug=a['outside'].mean(),ess=h['ess'].mean(),ess_aug=a['ess'].mean(),
       seconds_draws=tb-start,seconds_origin=tm-tb,seconds_mh=ta-tm,seconds_precision=ts-ta,seconds_aug=te-ts)
    R=(d[9]**2).sum((1,3))*d[6]**2
    for k,V in (('s',s),('c',z),('a',r)):
        probes=dict(unit=np.ones(n),theta=t,score=G,radial=np.tanh(G/(tau*np.sqrt(K))),phase=y[:,0,1].real)
        if k=='s':
            probes.update(heat=d[2][:,0],speed=d[5][:,0],residual=np.sqrt(R[:,0]),clean=y[:,0,0].real-d[9][:,0,0,0]*d[6][:,0])
        for j,x in probes.items():vals['valid_'+k+'_'+j]=float((V*x).mean())
        for j,x in [('precision',np.sum(G[:,None]/d[6]**2,axis=1)),('known',h['frozen_null']-G)]:
            vals['wrong_'+k+'_'+j]=float((V*x).mean())
    return vals
def run(worker=0,total=1):
    assert 0<=worker<total
    rows=[]
    for i in range(len(DESIGN)):
        for m in (3,1,2):
            if (3*i+m-1)%total!=worker:continue
            if not rows:block(i,m,30)
            t=time.perf_counter()
            r=[block(i,m,u)for u in range(24)]
            rows.extend(r)
            save(f'mixture_limit_sensor_run_{worker}',rows)
            v=lambda k:np.mean([a[k]for a in r])
            print(i,m,round(time.perf_counter()-t,2),*[round(v(k)/v('second'),4)for k in MAIN[:4]],flush=True)
def report(total=1):
    data=sum([table(f'mixture_limit_sensor_run_{j}')for j in range(total)],[])
    assert len(data)==27*24 and len({x['seed']for x in data})==27*24
    rows=[];rates=[]
    for i,(K,c) in enumerate(DESIGN):
        for m in (1,2,3):
            z=sorted([x for x in data if int(x['m'])==m and int(x['i'])==i],key=lambda x:int(x['u']))
            assert [int(x['u'])for x in z]==list(range(24))
            get=lambda k:np.array([float(x[k])for x in z])
            for k in list(z[0])[8:]:
                v=get(k);p=ttest_1samp(v,0.).pvalue if v.std()>1.e-14 else float(abs(v.mean())<1.e-14)
                plus=int((v>0.).sum());nz=int((v!=0.).sum())
                s=binomtest(plus,nz).pvalue if nz else 1.
                mid,l,h=ci(v)
                rows.append(dict(i=i,K=K,c=c,m=m,key=k,mean=mid,lo=l,hi=h,median=np.median(v),
                    plus=plus,nz=nz,p=p,sign=s,primary=int(k in MAIN),weak=int(k.startswith(('valid_','wrong_'))),
                    holm='',holm_sign='',holm_probe=''))
                if '_minus_' in k or k=='moment':
                    for b in (('moment2','moment_gap')if k=='moment'else('second','gap')):
                        d=get(b)
                        r=v.mean()/d.mean()
                        av,lo,hi=ci(r+(v-r*d)/d.mean())
                        rates.append(dict(i=i,K=K,c=c,m=m,key=k,base=b,ratio=av,lo=lo,hi=hi))
    assert adjust(rows)==135
    sr=[dict(a,p=a['sign'])for a in rows];assert adjust(sr)==135
    pr=[dict(a,holm='')for a in rows];nweak=adjust(pr,'weak')
    for a,b,d in zip(rows,sr,pr):
        a.update(holm_sign=b['holm'],holm_probe=d['holm'])
    save('mixture_limit_sensor_summary',rows)
    save('mixture_limit_sensor_ratios',rates)
    for k in MAIN:
        for metric in ('holm','holm_sign'):
            print(k,metric,*[sum(a['key']==k and a[metric]<.05 and h*a['mean']>0. for a in rows)for h in (1.,-1.)])
    print(nweak,*[sum(a['key'].startswith(k)and a['holm_probe']<.05 for a in rows)for k in ('valid_','wrong_')])
if __name__=='__main__':{'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
