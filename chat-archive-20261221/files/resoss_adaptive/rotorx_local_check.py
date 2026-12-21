"""Monte Carlo and algebra for single-record lag contrasts."""
from rotorx_local import *
from rotorx_pair import simulate,gaussian
import rotorx_triangle as tri
def compare():
    rng=np.random.default_rng(2316001000)
    rows=[]
    for r in (1,2,4):
        z=gaussian(rng,(12,H,r))
        D,F=products(z,True)
        direct=[];raw=[]
        for l,k,t in cells():
            a=z[:,t+l,:,None]*z[:,t,None,:].conj()
            b=z[:,t+l+k,:,None]*z[:,t+k,None,:].conj()
            v=a-b
            direct.append(.5*np.sum(abs(v)**2,axis=(1,2)))
            raw.append(.5*abs(np.trace(v,axis1=1,axis2=2))**2)
        err=max(abs(F-np.array(direct).T).max(),abs(D-np.array(raw).T).max())
        u=np.linalg.qr(gaussian(rng,(r,r)))[0]
        other=products(z@u,True)
        err=max(err,abs(D-other[0]).max(),abs(F-other[1]).max())
        if err>1.e-10:raise ArithmeticError('direct')
        rows.append(dict(channels=r,error=err))
    write('local_check',rows)
def low(n=32768):
    rows=[]
    rng=np.random.default_rng(2316001001)
    A,w,Z=graph()
    for ratio in (0.,1.,10.):
        v=local_covariance(ratio)[-1]
        p=analytic(ratio)
        groups=[]
        for sl in parts(n,512):
            m=sl.stop-sl.start
            W=np.cumsum(rng.normal(size=(m,H)),1)*np.sqrt(ratio)
            u=np.sqrt(2.)*gaussian(rng,(m,H))
            out={}
            for e in (.1,.03,.01,.003,.001):
                x=(char(e*W)+e*u)[:,:,None]
                D=products(x)
                base=tri.fields(x)['values']['main']
                out[e]=np.column_stack([D@w,D@p,base])
            groups.append(out)
        for e,z in mixed(groups).items():
            expect=np.exp(-ratio*e**2)-np.exp(-3.*ratio*e**2)
            for j,k in enumerate(('uniform','optimal','unmatched')):
                a=z[:,j];S=a.var(ddof=1)
                B=(w@v@w,p@v@p,np.nan)[j]
                row=dict(ratio=ratio,scale=e,key=k,n=n,observed=a.mean(),expected=expect,
                         variance=S,z=(a.mean()-expect)*np.sqrt(n/S),scaled2=S/e**2,scaled4=S/e**4,theory=B)
                rows.append(row)
                if j<2 and e==.001 and not np.isclose(row['scaled4'],B,rtol=.1):raise ArithmeticError(row)
        print('loss scaling',ratio,max(abs(r['z'])for r in rows if r['ratio']==ratio),flush=True)
    write('local_scale_check',rows)
def population(n=24576):
    rows=[]
    for i,law in enumerate(('white','colored','swap','window','mismatch','bounded')):
        rng=np.random.default_rng(2316001010+i)
        batches=[]
        for sl in parts(n,512):
            u,x,y=simulate(sl.stop-sl.start,rng,.075,1,law,expose=True)
            z=x.reshape(-1,H,x.shape[-1])
            q=y['q'];power=np.sum(abs(y['gain'])**2,axis=2)
            if law=='window':
                s=(np.arange(8)+.5)/8.
                a=np.exp((q[:,None]/2.+1j*y['drift'][:,0,None])*s)
                factor=abs(a.mean(1)*(1./a).mean(1))**2*np.exp(-2.*.16**2)
            else:factor=np.ones(len(q))
            scale=np.mean(power**2,axis=1)*factor
            D,F=products(z,True)
            values={}
            for l in (1,2,3):
                w=graph(l,l+2)[1]
                target=scale*np.exp(-q*l)*(-np.expm1(-2.*q))
                a=analytic(1.,l,l+2)
                for label,v in [('uniform',D@w),('matrix',F@w),('physical',D@a)]:
                    obs=v.reshape(-1,2).mean(1)
                    values[str(l)+'_'+label]=np.column_stack([obs,target,u])
            batches.append(values)
        maximum=0.
        for label,a in mixed(batches).items():
            for mode,u in [('mean',np.ones(n)),('linear',a[:,2])]:
                obs=a[:,0]*u;target=a[:,1]*u
                d=obs-target;se=d.std(ddof=1)/np.sqrt(n)
                r=dict(law=law,seed=2316001010+i,n=n,key=label,mode=mode,mean=obs.mean(),
                   expected=target.mean(),bias=d.mean(),se=se,z=d.mean()/se,model_valid=law!='bounded')
                rows.append(r)
                maximum=max(maximum,abs(r['z']))
        print('law',law,maximum,flush=True)
    write('local_population',rows)
    if max(abs(r['z'])for r in rows if r['model_valid'])>5.:
        raise ArithmeticError(max((r for r in rows if r['model_valid']),key=lambda r:abs(r['z'])))
if __name__=='__main__':
    tri.rank();theoretical();compare()
    if 'short'not in sys.argv:low();population()
