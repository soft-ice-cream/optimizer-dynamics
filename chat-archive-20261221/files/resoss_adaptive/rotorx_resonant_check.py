"""Independent test of algebra, tangent variance and physical signal means."""
from rotorx_resonant_data import *
import rotorx_triangle as triangle
def basic():
    rows=[]
    rng=np.random.default_rng(2316000000)
    for m in (2,3,4):
        x=gaussian(rng,(7,H,4));y=gaussian(rng,(7,H,4))
        z=observed(x,y,m,split=True)
        converted=[]
        for reverse in (False,True):
            first=x[:,::-1]if reverse else x
            second=y[:,::-1]if reverse else y
            def product(a,b):
                return np.stack([a.sum(1)*b.sum(1).conj(),a.sum(1)*b.sum(1).conj()-(a*b.conj()).sum(1)],axis=1)
            for t,p,d in designs(m):
                def f(a,l,r):return a[:,r+l]*a[:,r].conj()
                v=[]
                for l,k in ((2*m,2),(2*m-2,0)):
                    a=f(first,l,t)-f(first,l,t+p)
                    b=f(second,k,t-1)-f(second,k,t+d)
                    v.append(product(a,b))
                a=np.stack(v,axis=-1)
                converted.append(a.conj()if reverse else a)
        err=abs(z-np.stack(converted,1)).max()
        a=np.linalg.qr(gaussian(rng,(4,4)))[0];b=np.linalg.qr(gaussian(rng,(4,4)))[0]
        err=max(err,abs(observed(x@a,y@b,m)[:,:,0]-z[:,:,0]).max())
        if err>1.e-10:raise ArithmeticError(err)
        R,P=tangent(m)
        dx=gaussian(rng,(32,H));dy=gaussian(rng,(32,H))
        e=.0003
        def local(s):
            r=observed((1.+s*dx)[:,:,None],(1.+s*dy)[:,:,None],m)[:,:,0]
            return (r[:,:,0]-r[:,:,1]).real/s**2
        # Exact recovery of the quadratic coefficient of the sample quartic.
        finite=(4.*(local(e)+local(-e))-local(2.*e)-local(-2.*e))/6.
        exact=np.einsum('ni,kij,nj->nk',dx.real,R,dy.real)+np.einsum('ni,kij,nj->nk',dx.imag,P,dy.imag)
        tf=abs(finite-exact).max()
        if tf>1.e-8:raise ArithmeticError(tf)
        w,V=design_weight(m)
        if not np.allclose(w.sum(),1.)or np.min(np.linalg.eigvalsh(V))<-1.e-7:raise ArithmeticError('cov')
        B=contractions(m)
        assert np.allclose(B[:,0],B[:,1])
        rows.append(dict(m=m,positions=len(w),rank=np.linalg.matrix_rank(V),direct=err,quadratic=tf,
            minimum=w.min(),maximum=w.max(),static=V[0,0],uniform=V.mean(),physical=w@V@w,
            proper=B[:,0].mean(),improper=np.diff(contractions(m,mode='improper')[:,::-1],axis=1).mean()))
    write('resonant_check',rows)
    print('direct',max(r['direct']for r in rows),'tangent',max(r['quadratic']for r in rows),flush=True)
def variance(n=32768):
    rows=[];rng=np.random.default_rng(2316000001)
    for m in (2,3,4):
        w,V=design_weight(m)
        for q0 in (0.,1.):
            values=[];sizes=(.1,.03,.01,.003,.001)
            for sl in parts(n,384):
                k=sl.stop-sl.start
                h=np.cumsum(rng.normal(size=(k,H)),axis=1)*np.sqrt(q0)
                X=np.sqrt(2.)*gaussian(rng,(k,H));Y=np.sqrt(2.)*gaussian(rng,(k,H))
                r={}
                for j,e in enumerate(sizes):
                    x=char(e*h)+e*X
                    y=char(e*m*h)+e*Y
                    v=candidates(x[:,:,None],y[:,:,None],m)
                    r[j]=np.column_stack([v['raw'],v['single'],v['centered'],v['full']@w]).real
                values.append(r)
            z=mixed(values)
            for j,e in enumerate(sizes):
                arr=z[j]
                actual=arr.var(0,ddof=1)
                expected=np.exp(-q0*e*e*(m+m*m))*np.expm1(m*q0*e*e)
                for i,key in enumerate(('raw','single','uniform','physical')):
                    theory=(np.nan,V[0,0],V.mean(),w@V@w)[i]if q0==1. else np.nan
                    row=dict(m=m,key=key,ratio=q0,scale=e,n=n,mean=arr[:,i].mean(),expected=expected,
                        z=(arr[:,i].mean()-expected)*np.sqrt(n/actual[i]),variance=actual[i],
                        scaled2=actual[i]/e**2,scaled4=actual[i]/e**4,theory=theory)
                    rows.append(row)
                    if j==len(sizes)-1 and i>0 and q0==1. and not np.isclose(row['scaled4'],theory,rtol=.11):
                        raise ArithmeticError(row)
        print(m,'variance',max(abs(r['z'])for r in rows if r['m']==m),flush=True)
    write('resonant_scale_check',rows)
def population(n=24576):
    rows=[]
    cases=[('white','mixed',.2),('colored','plus',.25),('colored','minus',.25),
           ('colored','zero',.4),('jitter','plus',.25),('window','plus',.2),
           ('improper','mixed',.3),('decoy','zero',.85),('silent','zero',.85)]
    for m in (2,3,4):
        for j,(law,kind,noise)in enumerate(cases):
            seed=2316000100+m*20+j
            rng=np.random.default_rng(seed)
            values=[]
            for sl in parts(n,512):
                u,x,y,info=model(sl.stop-sl.start,m,rng,.045,noise,law,kind=kind,expose=True)
                v=moments(x,y,m,True)
                ref=reference(info,m,law)
                item={}
                for k,r in v.items():
                    item[k]=np.column_stack([r[:,0].real,r[:,1].real*4./3.,ref[k],u])
                values.append(item)
            maximum=0.
            for k,a in mixed(values).items():
                for s in (0,1):
                    for mode in ('level','linear'):
                        v0=np.ones(n)if mode=='level'else a[:,3]
                        d=(a[:,s]-a[:,2])*v0
                        se=d.std(ddof=1)/np.sqrt(n)
                        row=dict(m=m,law=law,kind=kind,noise=noise,key=k,cross=s,mode=mode,n=n,
                               seed=seed,observed=np.mean(v0*a[:,s]),expected=np.mean(v0*a[:,2]),
                               se=se,z=d.mean()/se)
                        rows.append(row)
                        maximum=max(maximum,abs(row['z']))
            print(m,law,kind,'max |z|',round(maximum,2),flush=True)
    write('resonant_population',rows)
    if max(abs(r['z'])for r in rows)>5.:raise ArithmeticError(max(rows,key=lambda r:abs(r['z'])))
if __name__=='__main__':
    triangle.rank();basic()
    if 'short'not in sys.argv:variance();population()
