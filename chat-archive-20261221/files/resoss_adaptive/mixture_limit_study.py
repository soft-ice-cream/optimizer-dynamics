"""Independent nonlinear experiments for frozen mixtures and exact control."""
from common import *
import mixture_limit as mix
import mixture_limit_block as mh
from period_core import draws
from weak_posterior import supervised,observable
import origin_project as op
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
DESIGN=[(K,c)for K in (12,48,96)for c in (.01,.1,1.)]+[(12,.36),(12,8.64),(192,.1)]
MAIN=('nonlinear','even','scorevar','meanvar')
A=.8
def block(i,m,u):
    K,c=DESIGN[i];tau=c/K
    n=256;seed=1971000000+300000*i+50000*m+100*u
    d=draws(n,K,m,seed)
    th=np.random.default_rng(seed+10).uniform(-A,A,n)
    start=time.perf_counter()
    y,labels=op.labels(d,m,th,tau)
    ta=time.perf_counter()
    p=mh.proposal(d,y,m,th,seed+20,tau,pool=16)
    tb=time.perf_counter()
    G=mix.predict(y,m,tau)
    tc=time.perf_counter()
    lin=observable(y,m,tau)
    td=time.perf_counter()
    odd=mix.predict(y,m,tau,odd=True)
    flag=mix.predict(y,m,tau,thermal=1,clock=1)
    band=mix.predict(y,m,tau,estimator='band')
    polar=mix.predict(y,m,tau,instant=False,polar=True)
    direct=labels['origin'];v=p['delta'];full=direct+v
    T=supervised(th/A,direct,p['frozen_null'])
    cor=T+(A/3.)*v
    pred=A*G/3.
    raw=p['naive_delta']
    B=lambda g:float(np.mean(g*(2.*direct-g)))
    sq=lambda g:float(np.mean(g**2))
    dot=lambda x,y:float(np.mean(x*y))
    diff=lambda g:float(np.mean((G-g)*(2.*direct-G-g)))
    var=lambda v:float(-np.mean(v*(2.*(direct-G)+v)))
    vals=dict(i=i,m=m,K=K,c=c,tau=tau,u=u,n=n,seed=seed,nonlinear=diff(lin),even=diff(odd),scorevar=var(v),
      meanvar=sq(T-pred)-sq(cor-pred),lower_linear=B(lin),lower_mix=B(G),lower_odd=B(odd),lower_flag=B(flag),
      lower_band=B(band),lower_polar=B(polar),lower_chi=B(p['frozen_null']),upper_old=sq(direct),upper_new=sq(full),
      raw_scorevar=sq(direct)-sq(full),gap_old=sq(direct-G),gap_new=sq(full-G),
      upper_moment_old=sq(T),upper_moment_new=sq(cor),raw_meanvar=sq(T)-sq(cor),
      err_moment_old=sq(T-pred),err_moment_new=sq(cor-pred),gap_steintarget=sq(supervised(th/A,full,G)-pred),
      scorevar_barker=var(p['barker']),scorevar_mh=var(p['metropolis']),scorevar_unchecked=var(raw),
      accept=p['accept'].mean(),outside=p['outside'].mean(),overlap=p['overlap'].mean(),beta=p['beta'].mean(),
      move=p['move'].mean(),ess=p['ess'].mean(),weight=dot(p['overlap'],(p['proposed']-p['frozen'])**2),
      seconds_origin=ta-start,seconds_proposal=tb-ta,seconds_mix=tc-tb,seconds_linear=td-tc)
    probes=dict(unit=np.ones(n),theta=th,score=G,noise1=d[6][:,0]-.09,
          nonlin=np.tanh(2.*lin/np.sqrt(K)/tau),cross=(G-lin),measured=y[:,0,0].real,
          even=G-odd,angular=np.tanh(G/np.sqrt(K)/tau)*d[6][:,1])
    for k,j in probes.items():
        vals['test_'+k]=dot(v,j)
        vals['wrong_'+k]=dot(raw,j)
    # The following probes are *not* guaranteed to be orthogonal to delta.
    vals.update(wrong_known=dot(v,p['frozen_null']),wrong_static=dot(v,p['frozen_null']-G))
    return vals
def run(worker=0,total=1):
    assert 0<=worker<total
    rows=[]
    for i in (1,4,7,6,0,3,9,10,2,5,8,11):
        for m in (3,1,2):
            if (3*i+m-1)%total!=worker:continue
            t=time.perf_counter()
            r=[block(i,m,u)for u in range(24)]
            rows.extend(r)
            save(f'mixture_limit_run_{worker}',rows)
            v=lambda k:np.mean([a[k]for a in r])
            print(i,m,round(time.perf_counter()-t,2),*[round(v(k)/v('upper_old'),5)for k in ('nonlinear','even','scorevar')],
                  round(v('meanvar')/v('upper_moment_old'),5),flush=True)
def report(total=1):
    data=sum([table(f'mixture_limit_run_{j}')for j in range(total)],[])
    assert len(data)==36*24 and len({x['seed']for x in data})==36*24
    rows=[];rates=[]
    for i,(K,c) in enumerate(DESIGN):
        for m in (1,2,3):
            z=sorted([x for x in data if int(x['m'])==m and int(x['i'])==i],key=lambda x:int(x['u']))
            assert len(z)==24 and [int(x['u'])for x in z]==list(range(24))
            get=lambda k:np.array([float(x[k])for x in z])
            for k in list(z[0])[8:]:
                v=get(k);p=ttest_1samp(v,0.).pvalue if v.std()>1.e-14 else float(abs(v.mean())<1.e-14)
                plus=int((v>0.).sum());nz=int((v!=0.).sum())
                s=binomtest(plus,nz).pvalue if nz else 1.
                mid,l,h=ci(v)
                rows.append(dict(i=i,K=K,c=c,m=m,key=k,mean=mid,lo=l,hi=h,median=np.median(v),
                    plus=plus,nz=nz,p=p,sign=s,primary=int(k in MAIN),weak=int(k.startswith(('test_','wrong_'))),
                    holm='',holm_sign='',holm_probe=''))
                if k.startswith(('upper','lower','gap','scorevar'))or k in MAIN or k in ('raw_scorevar','raw_meanvar'):
                    base='upper_moment_old' if k in ('meanvar','raw_meanvar')or 'moment'in k else 'upper_old'
                    den=[base]
                    if k in ('scorevar','meanvar'):den+=['gap_old'if k=='scorevar'else'err_moment_old']
                    if k in ('nonlinear','even'):den+=['lower_linear'if k=='nonlinear'else'lower_odd']
                    for b in den:
                        u=get(b)
                        r=v.mean()/u.mean()
                        av,a,d=ci(r+(v-r*u)/u.mean())
                        rates.append(dict(i=i,K=K,c=c,m=m,key=k,base=b,ratio=av,lo=a,hi=d))
    n=adjust(rows)
    assert n==144
    sr=[dict(a,p=a['sign'])for a in rows];assert adjust(sr)==144
    pr=[dict(a,holm='')for a in rows];nweak=adjust(pr,'weak')
    for a,b,d in zip(rows,sr,pr):
        a.update(holm_sign=b['holm'],holm_probe=d['holm'])
    save('mixture_limit_summary',rows)
    save('mixture_limit_ratios',rates)
    for k in MAIN:
        for metric in ('holm','holm_sign'):
            print(k,metric,*[sum(a['key']==k and a[metric]<.05 and h*a['mean']>0. for a in rows)for h in (1.,-1.)])
    print(nweak,*[sum(a['key'].startswith(k)and a['holm_probe']<.05 for a in rows)for k in ('test_','wrong_')])
if __name__=='__main__':{'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
