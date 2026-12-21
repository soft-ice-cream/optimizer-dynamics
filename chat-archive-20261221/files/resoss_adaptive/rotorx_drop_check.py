"""Sensor masking, Student integral, complex perturbation and resolution checks."""
from rotorx_drop_pre import *
def analytic():
    rng=np.random.default_rng(2314000101)
    y=rng.normal(size=(23,H,S))+1j*rng.normal(size=(23,H,S))
    o=rng.normal(size=(23,P))+1j*rng.normal(size=(23,P))
    p=posterior(y,o,temporal(2,.2,trend=0.))
    a=static(p)
    b=spatial(y,o,0.)[0]
    coef=np.stack([np.linalg.lstsq(u[:,1:],u[:,0],rcond=None)[0]for u in y])
    eq=max(abs(a-b).max(),abs(a[:,1]-np.sum(o*coef,axis=1)).max())
    zero=abs(isotropic(p,0.)-a).max()
    rows=[]
    for var in (.001,.04,.2):
        gh=mixture(p,None,2,var/4.,'complex',48)
        true=isotropic(p,var)
        c=abs(gh-true)
        rows.append(dict(variance=var,ols=eq,zero=zero,complex_mean=c[:,1].max(),phase=c[:,0].max()))
    print('analytic',eq,zero,max(x['phase']for x in rows),flush=True)
    if max(eq,zero,max(max(x['phase'],x['complex_mean'])for x in rows))>2.e-7:raise ArithmeticError(rows)
    write('drop_analytic',rows)
def real_check():
    rng=np.random.default_rng(2314000102)
    rows=[]
    for tag in ('rotor','d10','d30'):
        for m in (2,3,4):
            d,src=stage(tag,m)
            idx=np.arange(2,4*d['n'],71)
            for j in (0,3):
                x,r=observations(d,src,j)
                h=GRIDS[tag][j];step=DURATION.get(tag,.2)
                x=x[idx];r=r[idx]
                w=velocity(x,m)
                z=batch(x,r,m,h,step,w)
                other=batch(x,r,m,h,step,w,n=-1)
                freq=batch(x,r,m,h,step,N=8192)
                U=char(rng.uniform(-np.pi,np.pi,size=(len(x),4,2)))*rng.lognormal(size=(len(x),4,2))
                sel=np.array([0,2,3,1])
                x1=(x*U[:,:,None,:])[:,sel]
                r1=(r*U[:,1:])[:,sel[1:]-1]
                test=batch(x1,r1,m,h,step,w)
                for k,v in z.items():
                    if k in ('context','anchor'):continue
                    high=abs(v-other[k]);diff=abs(v-freq[k])
                    equiv=abs(test[k]-v*unit(U[:,[0],1]))
                    rows.append(dict(tag=tag,m=m,h=h,key=k,queries=len(x),
                          rotation=equiv.max(),phase=high[:,0].max(),value=high[:,1].max(),
                          frequency_phase=diff[:,0].max(),frequency_value=diff[:,1].max(),
                          omega=max(abs(angle(w[0]-velocity(x,m,8192)[0])))if k=='trend'else ''))
                    if max(equiv.max(),high.max())>2.e-6:raise ArithmeticError(rows[-1])
            print(tag,m,'max',max(r['rotation']for r in rows),max(r['phase']for r in rows),flush=True)
    write('drop_check',rows)
def grouped():
    d,src=stage('rotor',2)
    idx=np.arange(0,1200,59)
    h=8;g=3
    x,r=observations(d,src,g)
    x=x.reshape(-1,4,4,H,2)[idx].reshape(-1,4,H,2)
    r=r.reshape(-1,4,3,2)[idx].reshape(-1,3,2)
    velocity0=velocity(d['hist'][idx],2)
    v=tuple(np.repeat(z,4,axis=0)for z in velocity0)
    joint=batch(x,r,2,h,.2,v)
    alone=batch(x,r,2,h,.2)
    checks=[dict(key=k,error=abs(z-alone[k]).max())for k,z in joint.items()]
    if max(r['error']for r in checks)>1.e-6:raise ArithmeticError(max(checks,key=lambda r:r['error']))
    write('drop_batch',checks)
if __name__=='__main__':analytic();grouped();real_check()
