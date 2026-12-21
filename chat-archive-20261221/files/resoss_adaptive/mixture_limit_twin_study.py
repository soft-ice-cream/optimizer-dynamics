"""Paired control diagnostic, preregistered in mixture_limit_twin_protocol.md."""
from common import np,time,sys,ci,save,table
from period_core import draws
from mixture_limit_twin import labels,expected,quantile,L,H
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust

DESIGN=[(m,12,c) for c in (.01,.1,8.64) for m in (1,2,3)]
DESIGN.extend((3,K,c)for K,c in [(12,.0003),(12,.03),(12,.36),(12,1.),(48,.1),(96,.1),(2,.01),(4,.01)])
MAIN=('over_origin','over_average')

def block(i,u):
    m,K,c=DESIGN[i]
    tau=c/K;n=256
    seed=1979000000+10000*i+100*u
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+10).uniform(-.8,.8,n)
    y,r=labels(d,m,t,tau,seed=seed+20)
    a=r['origin'];b=r['twin'];x=r['sensor'];z=r['sensor_twin']
    energy=lambda x:np.mean(x*x)
    V=.5*energy(a-b);Vs=.5*energy(x-z)
    Vc=.5*energy(r['capped']-r['capped_twin'])
    F=(d[9]**2).sum((1,3))*d[6]**2
    mean=expected(F,K)
    variance=expected(F,K,2)-mean**2
    p=r['precision'];q=r['precision_twin']
    if not np.all(variance>0.): raise ArithmeticError('Variance of precision.')
    s=(p-mean)/np.sqrt(variance)
    ss=(q-mean)/np.sqrt(variance)
    vals=dict(i=i,m=m,K=K,c=c,u=u,n=n,seed=seed,V=V,Vs=Vs,Vc=Vc,origin=.5*(energy(a)+energy(b)),
       over_origin=V-Vs,over_average=.5*V-Vs,coefficient=.5*energy((a-b)-(x-z)),
       conditionally_averaged=energy(.5*(a+b)),corrected=.5*(energy(x)+energy(z)),
       weak_label=(a-b).mean(),weak_power=energy(a)-energy(b),
       weak_mean=s.mean(),weak_mean2=ss.mean(),weak_cross=np.mean(s*ss),
       weak_variance=.5*energy(s-ss)-1.,weak_gain=(energy(a)-energy(x))-(V-Vs),
       weak_gain2=(energy(b)-energy(z))-(V-Vs),maxratio=r['ratio'].max(),
       num_capped=(r['ratio']>1.).sum(),cap_consistency=abs(r['ratio']-r['ratio_twin']).max(),
       measurement_error=r['measurement_error'])
    if not np.isfinite(list(vals.values())).all()or vals['cap_consistency']>1.e-10:
        raise ArithmeticError('Invariance check failed.')
    return vals

def check():
    # Independent integration in log-precision coordinates, centered at the mode.
    from scipy.integrate import quad
    rows=[]
    for K in (2,4,12,48,96,192,512):
        for r in np.array([0.,1.e-4,.25,1.,4.,1.e3])*K*.018**2:
            t=np.array([.0001,.1,.5,.9,.9999])
            u=quantile(2*r+0.*t,K,t)
            a=K-.5
            peak=np.log(np.clip(a/max(r,1.e-90),L,H))
            def value(z):
                return np.exp(a*(z-peak)-r*(np.exp(z)-np.exp(peak)))
            def mass(x):
                width=1./max(np.sqrt(a),abs(a-r*np.exp(peak)))
                pts=peak+width*np.array([-48.,-32.,-20.,-5.,-1.,0.,1.,5.,20.,32.,48.])
                return quad(value,np.log(L),np.log(x),epsabs=1.e-14,epsrel=1.e-11,
                            points=pts[(pts>np.log(L))&(pts<np.log(x))])[0]
            err=np.max(abs(np.array([mass(v)/mass(H) for v in u])-t))
            rows.append(dict(K=K,rate=r,error=err))
    assert max(x['error']for x in rows)<1.e-9,rows
    save('mixture_limit_twin_quantile',rows)
    print('quantile',max(x['error']for x in rows))

def run(worker=0,total=1):
    rows=[]
    for i in range(len(DESIGN)):
        if i%total!=worker:continue
        start=time.perf_counter()
        z=[block(i,u)for u in range(24)]
        rows.extend(z)
        save(f'mixture_limit_twin_run_{worker}',rows)
        avg=lambda k:np.mean([j[k]for j in z])
        print(i,DESIGN[i],round(time.perf_counter()-start,1),round(avg('V')/avg('origin'),5),
              round(avg('over_origin')/avg('V'),5),flush=True)

def report(total=1):
    data=sum([table(f'mixture_limit_twin_run_{k}')for k in range(total)],[])
    assert len(data)==len(DESIGN)*24 and len({r['seed']for r in data})==len(data)
    out=[];ratios=[]
    for i,(m,K,c)in enumerate(DESIGN):
        group=sorted([x for x in data if int(x['i'])==i],key=lambda x:int(x['u']))
        assert [int(x['u'])for x in group]==list(range(24))
        col=lambda k:np.array([float(r[k])for r in group])
        for key in list(group[0])[7:]:
            v=col(key)
            p=ttest_1samp(v,0.).pvalue if v.std()>1.e-14 else float(abs(v.mean())<1.e-14)
            plus=int((v>0.).sum());nz=int((v!=0.).sum())
            s=binomtest(plus,nz).pvalue if nz else 1.
            avg,lo,hi=ci(v)
            out.append(dict(i=i,m=m,K=K,c=c,key=key,mean=avg,lo=lo,hi=hi,maximum=v.max(),
                            plus=plus,nz=nz,p=p,sign=s,primary=int(key in MAIN),weak=int(key.startswith('weak_')),
                            holm='',holm_sign='',holm_probe=''))
            if key in MAIN+('V','Vs','Vc','coefficient'):
                for base in ('V','origin'):
                    if key==base:continue
                    den=col(base)
                    r=v.mean()/den.mean()
                    a,b,d=ci(r+(v-r*den)/den.mean())
                    ratios.append(dict(i=i,m=m,K=K,c=c,key=key,base=base,ratio=a,lo=b,hi=d))
    assert adjust(out)==34
    sign=[dict(r,p=r['sign'])for r in out];assert adjust(sign)==34
    probe=[dict(r,holm='')for r in out];N=adjust(probe,'weak')
    for row,s,q in zip(out,sign,probe):
        row.update(holm_sign=s['holm'],holm_probe=q['holm'])
    save('mixture_limit_twin_summary',out)
    save('mixture_limit_twin_ratios',ratios)
    for key in MAIN:
        for metric in ('holm','holm_sign'):
            print(key,metric,*[sum(r['key']==key and r[metric]<.05 and r['mean']*i>0. for r in out)for i in (1.,-1.)])
    print('weak probes',N,sum(x['weak']and x['holm_probe']<.05 for x in out))
    for k in ('maxratio','cap_consistency','measurement_error'):
        print(k,max(float(r[k])for r in data))
if __name__=='__main__':{'run':run,'report':report,'check':check}[sys.argv[1]](*map(int,sys.argv[2:]))
