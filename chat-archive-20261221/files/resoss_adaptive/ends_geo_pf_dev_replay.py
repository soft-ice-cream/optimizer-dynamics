"""Development studies only. Run individual functions by CLI name."""
import sys

def pfpilot():
    from common import np,time,save
    import ends_geo_pf_check as check
    import ends_geo_pf as pf
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    for i in (0,1,2,3):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008410000+1000*i
     n=320
     d=draws(n,K,m,seed)
     for policy in ('proposal','target'):
      for threshold in (0.,.15,.5,.8):
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,count=25,pool=12,policy=policy,threshold=threshold)
       if threshold==0. and policy=='proposal':
        f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       corr=M*(r-b['raw'])*r
       row=dict(m=m,c=c,policy=policy,threshold=threshold,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),
           neff=b['neff'].mean(),neff0=b['static_neff'].mean(),retained=b['static_anchor'].mean(),
           steps=b['resampled'].mean(),sec=time.perf_counter()-t0)
       rows.append(row)
       print(*[round(float(k),5) if j>2 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_dev0',rows)

def mappilot():
    from common import np,time,save
    import ends_geo_pf_map_check as check
    import ends_geo_pf_map as pf
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    for i in (0,1,2,3,6,9,12):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008430000+1000*i
     n=384 if K==12 else 224
     d=draws(n,K,m,seed)
     pars=[(1,1,1.,0.),(0,1,1.,0.),(2,1,1.,0.),(1,1,-1.,0.),(1,25,1.,0.)]
     if i<3:pars+=[(1,25,1.,.5),(2,25,1.,.3)]
     for it,count,rot,threshold in pars:
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,count=count,pool=12 if count>1 else 1,iterations=it,
                 rotation=rot,threshold=threshold,mode='feedback',chunk=32)
       if count==1 and it==1 and rot>0.:
        f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       raw=M*(study.bound.gain(b['old'])-study.bound.reward(f,b['old']))
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,it=it,count=count,rot=rot,threshold=threshold,
           gap=gap.mean(),se=gap.std()/np.sqrt(n),old=raw.mean(),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),
           neff=b['neff'].mean(),neff0=b['static_neff'].mean(),sec=time.perf_counter()-t0)
       rows.append(row)
       print(*[float('%.5g'%k) if j>5 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_map_dev',rows)

def mapverify():
    from common import np,time,save
    import ends_geo_pf_map as pf
    import ends_geo_bound_study as study
    from period_core import draws
    rows=[]
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     for j,(mode,count,threshold) in enumerate((('prior',1,0.),('feedback',1,0.),('prior',13,.45))):
      if count>1 and i>=3:continue
      seed=3008450000+1000*i+10*j
      n=8192 if count==1 else 4096
      d=draws(n,K,m,seed)
      t0=time.perf_counter()
      b=pf.bank(d,m,tau,seed+1,count=count,pool=8 if count>1 else 1,iterations=1,
                threshold=threshold,mode=mode,chunk=64)
      dt=time.perf_counter()-t0
      f=study.base(b['y'],m,tau)
      r=b['label'];M=b['M']
      gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
      raw=M*(study.bound.gain(b['old'])-study.bound.reward(f,b['old']))
      z=M*(r-b['anchor_sign'])
      vals=dict(gap=gap,old=raw,change=raw-gap,sign=z,projection=z*r,logit=z*f,dominance=z*np.sign(f),
                cross=M*(r-b['raw'])*r,ESS=b['neff'],stay=b['static_anchor'])
      row=dict(m=m,K=K,c=c,mode=mode,count=count,threshold=threshold,n=n,seed=seed,sec=dt)
      for k,v in vals.items():
       row[k]=v.mean()
       row[k+'_se']=v.std(ddof=1)/np.sqrt(n)
      rows.append(row)
      print(m,c,mode,count,round(dt,1),*[float('%.4g'%row[q])for q in ('gap','gap_se','old')],
           *[round(row[q]/max(1.e-15,row[q+'_se']),2)for q in ('sign','projection','logit','dominance','cross')])
      save('ends_geo_pf_map_verify',rows)

def pfspilot():
    from common import np,time,save
    import ends_geo_pf_static_check as check
    import ends_geo_pf_static as pf
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    sels=dict(none=(),det=((4,.9),),sensor=((7,.65),(8,.65)),thermal=((0,.6),(1,.6),(2,.4),(3,.4)),
              nu=((5,.8),),base=pf.DEFAULT,full=check.FULL,half=tuple((j,v*.5)for j,v in check.FULL))
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008480000+1000*i
     n=1024
     d=draws(n,K,m,seed)
     for name,sched in sels.items():
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,schedule=sched,chunk=128)
       dt=time.perf_counter()-t0
       if name=='none':
        f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if name=='none':old=gap
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,method=name,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>3 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_static_dev',rows)

def routepilot():
    from common import np,time,save
    import ends_geo_pf_static_check as check
    import ends_geo_pf_static as pf
    import ends_geo_bound_study as study
    from period_core import draws
    rows=[]
    routes={'base':check.FULL}
    def route(a,b,c,d,e,f):
     return ((4,a),(7,b),(8,b),(0,c),(1,c),(2,d),(3,d),(5,e),(4,f))
    routes.update(unit=route(1.,1.,1.,1.,1.,0.),medium=route(.8,.8,.9,.7,.5,.1),
       reverse=route(.7,.9,.8,.8,.4,.15)[::-1],repeat=route(.4,.4,.4,.35,.3,.1)*2,
       reduced=route(.75,.4,.8,.75,0.,.1),scaled=route(.9,1.1,1.25,1.25,1.,.2))
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008510000+1000*i;n=2048
     d=draws(n,K,m,seed)
     for name,sched in routes.items():
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,schedule=tuple((j,s)for j,s in sched if s),chunk=128)
       dt=time.perf_counter()-t0
       if name=='base':f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if name=='base':old=gap
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,method=name,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>3 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_route_dev',rows)

def smopilot():
    from common import np,time,save
    import ends_geo_pf_smooth as pf
    import ends_geo_pf_static as static
    import ends_geo_bound_study as study
    from period_core import draws
    rows=[]
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008520000+1000*i
     n=1024
     d=draws(n,K,m,seed)
     for sweeps,local in ((0,1),(1,1),(1,0),(2,1),(2,0)):
       t0=time.perf_counter()
       if not sweeps:
        b=static.bank(d,m,tau,seed+1,schedule=pf.FULL,chunk=64)
       else:
        b=pf.bank(d,m,tau,seed+1,sweeps=sweeps,local=bool(local),chunk=64)
       dt=time.perf_counter()-t0
       if not sweeps:f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if not sweeps:old=gap
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,sweeps=sweeps,local=local,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>4 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_smooth_dev',rows)

def staticNpilot():
    from common import np,time,save
    import ends_geo_pf_smooth as sm
    import ends_geo_pf_static as pf
    import ends_geo_bound_study as study
    from period_core import draws
    rows=[]
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008530000+1000*i
     n=768
     d=draws(n,K,m,seed)
     for sched,count,th in ((sm.FULL,1,0.),((),13,0.),(sm.FULL,13,0.),(sm.FULL,13,.4),(sm.FULL,25,0.)):
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,schedule=sched,chunk=32,count=count,pool=8,threshold=th)
       dt=time.perf_counter()-t0
       if count==1:f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if count==1:old=gap
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,full=len(sched)>0,count=count,th=th,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),
           neff=b['neff'].mean(),stay=b['static_anchor'].mean(),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>5 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_static_count_dev',rows)

def smoNpilot():
    from common import np,time,save
    import ends_geo_pf_smooth as pf
    import ends_geo_pf_smooth_check as check
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008550000+1000*i;n=768
     d=draws(n,K,m,seed)
     for sweeps,count in ((2,1),(3,1),(4,1),(2,9),(3,17)):
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,sweeps=sweeps,count=count,pool=12,chunk=16 if count>1 else 96)
       dt=time.perf_counter()-t0
       if sweeps==2 and count==1:f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if sweeps==2 and count==1:old=gap
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,sweeps=sweeps,count=count,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),neff=b['neff'].mean(),
           stay=b['static_anchor'].mean(),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>4 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_smooth_count_dev',rows)

def locpilot():
    from common import np,time,save
    import ends_geo_pf_local as pf
    import ends_geo_pf_local_check as check
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    for i in (0,1,2,3):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008590000+1000*i;n=640
     d=draws(n,K,m,seed)
     for h,v in ((0.,0.),(.65,.0),(.0,.65),(.5,.5),(.85,.5),(.85,.85),(.95,.95)):
       t0=time.perf_counter()
       b=pf.bank(d,m,tau,seed+1,static=h,path=v,initial=v,count=9,pool=8,chunk=24)
       dt=time.perf_counter()-t0
       if h==v==0.:f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if h==v==0.:old=gap
       corr=M*(r-b['raw'])*r
       row=dict(m=m,K=K,c=c,static=h,path=v,gap=gap.mean(),se=gap.std()/np.sqrt(n),
           improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),neff=b['neff'].mean(),
           stay=b['static_anchor'].mean(),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>4 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_local_dev',rows)

def lapdev():
    from common import np,time,save
    import ends_geo_pf_laplace as lap
    import ends_geo_pf_smooth as sm
    import ends_geo_bound_study as study
    from period_core import draws
    rows=[]
    for i in (0,1,2,3):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008610000+1000*i
     n=512
     d=draws(n,K,m,seed)
     y,M,r=sm.labels(d,m,tau,seed+1,sweeps=2,chunk=128)
     f=study.base(y,m,tau)
     old=study.bound.reward(f,r);gap=study.bound.gain(r)-old
     print('design',i,gap.mean(),gap.std()/np.sqrt(n),flush=True)
     for sw,att,br,dr,heat,clock in ((1,1.,1.,.5,1,2),(2,1.,1.,.5,1,2),(2,1.,1.,.5,2,2),
                (2,0.,1.,0.,2,2),(2,1.,0.,1.,2,2),(3,1.,1.,.5,2,2)):
       t0=time.perf_counter()
       z=lap.predict(y,m,tau,clock=clock,sweeps=sw,atten=att,bridge=br,thermal_drift=dr,thermal=heat)
       dt=time.perf_counter()-t0
       z=np.clip(z,-10.,10.)
       change=study.bound.reward(z,r)-old
       err=np.tanh(z)-np.tanh(f)
       dot=np.mean(err*(r-np.tanh(f)))
       norm=np.mean(err**2)
       row=dict(m=m,K=K,c=c,sweeps=sw,atten=att,bridge=br,drift=dr,heat=heat,clock=clock,
          gap=gap.mean(),improve=change.mean(),se=change.std()/np.sqrt(n),dot=dot,norm=norm,
          beta=dot/norm,sec=dt)
       rows.append(row)
       print(*[float('%.4g'%row[k])for k in ('sweeps','atten','bridge','drift','heat','improve','se','beta','sec')],flush=True)
       save('ends_geo_pf_laplace_dev',rows)

def lapdev2():
    from common import np,time,save
    import ends_geo_pf_laplace as lap
    import ends_geo_pf_laplace_check as check
    import ends_geo_pf_smooth as sm
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    for i in (0,1,2,3):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008630000+1000*i;n=2048
     d=draws(n,K,m,seed)
     y,M,r=sm.labels(d,m,tau,seed+1,sweeps=2,chunk=128)
     f=study.base(y,m,tau)
     old=study.bound.reward(f,r);gap=study.bound.gain(r)-old
     for sw,heat,clock in ((2,2,2),(3,2,3)):
       t0=time.perf_counter()
       z=lap.predict(y,m,tau,clock=clock,sweeps=sw,thermal=heat)
       dt=time.perf_counter()-t0
       z=np.clip(z,-10.,10.)
       delta=np.tanh(z)-np.tanh(f)
       for alpha in (1.,.45,-.45):
        u=f+alpha*(z-f) if alpha>0. else np.arctanh(np.tanh(f)-alpha*delta)
        change=study.bound.reward(u,r)-old
        row=dict(m=m,K=K,c=c,sweeps=sw,heat=heat,clock=clock,alpha=alpha,
           gap=gap.mean(),improve=change.mean(),se=change.std()/np.sqrt(n),sec=dt)
        rows.append(row)
        print(*[float('%.4g'%row[k])for k in ('m','c','sweeps','alpha','improve','se','sec')],flush=True)
       save('ends_geo_pf_laplace_dev2',rows)

def adjpilot():
    from common import np,time,save
    import ends_geo_pf_adjoint as adj
    import ends_geo_pf_adjoint_check as check
    import ends_geo_pf_smooth as sm
    import ends_geo_bound_study as study
    from period_core import draws
    check.check()
    rows=[]
    for i in (0,1,2,3,6,9):
     m,K,c=study.DESIGN[i];tau=c/K
     seed=3008650000+1000*i;n=1024
     d=draws(n,K,m,seed)
     configs=(('smooth',2,0,0.),('triangular',2,1,0.),('symmetric',2,1,0.),('auxiliary',2,1,0.),
              ('symmetric',2,2,0.),('symmetric',2,1,1.),('symmetric',3,1,0.))
     for method,sw,it,att in configs:
       t0=time.perf_counter()
       if method=='smooth':b=sm.bank(d,m,tau,seed+1,sweeps=2,chunk=64)
       else:b=adj.bank(d,m,tau,seed+1,method=method,sweeps=sw,iterations=it,atten=att,chunk=64)
       dt=time.perf_counter()-t0
       if method=='smooth':f=study.base(b['y'],m,tau)
       r=b['label'];M=b['M']
       gap=M*(study.bound.gain(r)-study.bound.reward(f,r))
       if method=='smooth':old=gap
       corr=M*(r-b['anchor_sign'])*r
       row=dict(m=m,K=K,c=c,method=method,sweeps=sw,it=it,atten=att,gap=gap.mean(),
           se=gap.std()/np.sqrt(n),improvement=(old-gap).mean(),se_change=(old-gap).std()/np.sqrt(n),
           projection=corr.mean(),se_proj=corr.std()/np.sqrt(n),sec=dt)
       rows.append(row)
       print(*[float('%.5g'%k) if j>6 else k for j,k in enumerate(row.values())],flush=True)
       save('ends_geo_pf_adjoint_dev',rows)

if __name__=='__main__':
    methods={fn.__name__:fn for fn in (pfpilot,mappilot,mapverify,pfspilot,routepilot,smopilot,staticNpilot,smoNpilot,locpilot,lapdev,lapdev2,adjpilot)}
    methods[sys.argv[1]]()
