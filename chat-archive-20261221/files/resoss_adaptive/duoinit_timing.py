"""Single-thread wall time after JIT, representative batches with paired repetitions."""
from common import np,save,time,sys
import duoinit_core as dc
import duoinit_fastlaw as fastlaw
import duoinit_gate as compact
import duo_precision as prec
import duo_physics as ph
from duo_moments import correct
import period_tangent_bound as pt
import origin_minimum as one
N=256
TAU=(.0025,.03,.12,.72)
def data(m,i,u):
    s=2432000000+100000*i+10000*m+4*u
    tau=TAU[i]
    rand=np.random.default_rng(s+1)
    d=dc.draws(N,12,m,s,tau)
    t=rand.uniform(-.8,.8,(N,2))
    x=np.ascontiguousarray(t[:,0])
    y=ph.labels(d,m,t,tau,fast=True)[0]
    law=dc.static_law(d,m,y,tau)
    methods={
        'both':lambda:dc.labels(d,m,t,tau),
        'fc':lambda:ph.labels(d,m,t,tau,blind=True),
        'equal_both':lambda:dc.labels(d,m,x[:,None],tau),
        'equal_fixed':lambda:pt.generate(d,m,x,tau,'all'),
        'equal_moved':lambda:one.labels(d,m,x,tau),
        'law':lambda:dc.static_law(d,m,y,tau),
        'law_fast':lambda:fastlaw.static_law(d,m,y,tau),
        'gate':lambda:prec.gate(law,law['H'],4),
        'gate_fast':lambda:compact.gate(law,law['H'],4)}
    return methods,rand,t
def timed(methods,rand,t):
    clocks={};cpu={};values={}
    for k in rand.permutation(list(methods)).tolist():
        start=time.perf_counter()
        s=time.process_time()
        r=methods[k]()
        cpu[k]=time.process_time()-s
        clocks[k]=time.perf_counter()-start
        values[k]=r
    eq=values['equal_both'][1]
    e=values['both'][1]
    s=values['law']
    z=values['law_fast']
    err=max(abs(s[k]-z[k]).max()for k in s)
    err=max(err,abs(values['both'][0]-values['fc'][0]).max(),
            abs(values['equal_fixed'][1]-eq['minimum'].sum(1)).max(),
            abs(values['equal_moved'][1]-eq['reduced'].sum(1)).max())
    bad=abs(correct(t,e['reduced'],values['gate'][0],4)-correct(t,e['reduced'],values['gate_fast'][0],4)).max()
    assert err<1.e-7 and bad<1.e-6,(err,bad)
    a,b=clocks['law'],clocks['law_fast']
    c,d=clocks['gate'],clocks['gate_fast']
    return dict(**clocks,**{'cpu_'+k:v for k,v in cpu.items()},err=err,gate_err=bad,
                matched=(clocks['equal_fixed']+clocks['equal_moved'])/clocks['equal_both'],
                relative_fc=clocks['both']/clocks['fc'],speed_law=a/b,speed_gate=c/d,
                time_standard=clocks['both']+a+c,time_fast=clocks['both']+b+d,
                speed_total=(clocks['both']+a+c)/(clocks['both']+b+d))
def run():
    timed(*data(3,3,99))
    print('Warmed',flush=True)
    rows=[]
    for u in range(15):
        pairs=[(m,i)for m in (1,2,3)for i in range(4)]
        for j in np.random.default_rng(2432600000+u).permutation(len(pairs)):
            m,i=pairs[j]
            rows.append(dict(m=m,i=i,tau=TAU[i],u=u,n=N,**timed(*data(m,i,u))))
        print('replicate',u,'max score,gate discrepancy',max(x['err']for x in rows),max(x['gate_err']for x in rows),flush=True)
        save('duoinit_timing_runs',rows)
    stats=[]
    names=list(rows[0])[5:]
    for m in (1,2,3):
        for i,tau in enumerate(TAU):
            z=[x for x in rows if x['m']==m and x['i']==i]
            r=dict(m=m,i=i,tau=tau)
            for name in names:
                r[name+'_p25'],r[name],r[name+'_p75']=np.quantile([x[name]for x in z],[.25,.5,.75])
            stats.append(r)
            print(m,tau,*[round(r[k],4)for k in ['both','fc','time_standard','time_fast','speed_law','speed_gate','matched','relative_fc','speed_total']])
    save('duoinit_timing',stats)
def scaling():
    rows=[]
    for i,K in enumerate((2,4,12,24,64,128,256)):
        n=min(256,max(8,2048//K))
        for m in (1,2,3):
            s=2433000000+1000*i+100*m
            d=dc.draws(n,K,m,s,.72)
            t=np.random.default_rng(s+1).uniform(-.8,.8,(n,2))
            y=ph.labels(d,m,t,.72,fast=True)[0]
            reference=dc.static_law(d,m,y)
            fast=fastlaw.static_law(d,m,y)
            err={k:abs(fast[k]-reference[k]).max()for k in reference}
            assert max(err.values())<1.e-7,(K,m,err)
            times=[]
            for _ in range(9):
                a=time.perf_counter()
                fn=dc.static_law(d,m,y)
                b=time.perf_counter()
                gg=fastlaw.static_law(d,m,y)
                c=time.perf_counter()
                times.append([b-a,c-b,(b-a)/(c-b)])
            old,new,speed=np.median(times,0)
            print(K,m,n,'times in us/trajectory',old*1.e6/n,new*1.e6/n,'speed',speed,'error',max(err.values()),flush=True)
            rows.append(dict(K=K,m=m,n=n,old=old,new=new,speed=speed,**err))
    save('duoinit_scaling',rows)
if __name__=='__main__':{'run':run,'scaling':scaling}[sys.argv[1]]()
