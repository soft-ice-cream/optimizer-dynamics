"""Numerical marginalization of odd-tilted phase densities.

A coarse scan proposes angles only. Retained angles are recomputed with the
original deterministic microstep map. All final log weights have the same
normalized Gaussian prior and Jacobian. An unpruned mode checks the selection.
"""
from skew_training import *
from skew_training import _matched
from orbit_tangent import fields
@njit
def _retain(Y,rot,prior,f,idx,coeff,cut):
    n=len(Y);M=len(rot)
    p=np.empty(14);scores=np.empty((n,M))
    for i in range(n):
        u,v,z,w=Y[i]
        for j in range(M):
            c0,c1,c2,c3=coeff[j];h=idx[j]
            for k in range(14):
                p[k]=c0*f[i,h,k]+c1*f[i,h+1,k]+c2*f[i,h+2,k]+c3*f[i,h+3,k]
            b=prior[j]-p[4]-p[6]-p[9]-p[13]
            x,y,r,l=rot[j]
            a0=(x*u-y*v-p[0])*exp(-p[4])
            a1=(x*v+y*u-p[1]-p[5]*a0)*exp(-p[6])
            a2=(r*z-l*w-p[2]-p[7]*a0-p[8]*a1)*exp(-p[9])
            a3=(r*w+l*z-p[3]-p[10]*a0-p[11]*a1-p[12]*a2)*exp(-p[13])
            scores[i,j]=b-.5*(a0*a0+a1*a1+a2*a2+a3*a3)
        mx=scores[i].max()
        for j in range(M):scores[i,j]-=mx
    return scores>=(-cut)
def propose(z,t,d,Y,size=None,rad=9.,step=.16,cut=32.):
    if d.nu==0.:return np.arange(len(z)),np.zeros(len(z)),np.zeros(len(z)),Y
    if size is None:size=mesh(d)
    pieces=max(4,int(np.ceil(2.*rad*clock_std(d)/step)))
    U,idx,c,rot,q=gridmix(d,size,rad,pieces)
    phi=np.linspace(-rad*clock_std(d),rad*clock_std(d),size+1)
    if cut>0.:
        E,V,B=conditional(z,t,d,U)
        f=fields(E+B,V)
        select=_retain(Y,rot,q,f,idx,c,cut)
        # Include neighbors of each proposed angular interval.
        select[:,1:]|=select[:,:-1].copy()
        select[:,:-1]|=select[:,1:].copy()
        i,j=np.where(select)
    else:
        i=np.repeat(np.arange(len(z)),size+1);j=np.tile(np.arange(size+1),len(z))
    return i,phi[j],q[j],stack(unstack(Y[i])*unstack(rot[j]))
def base_state(z,t,d,angle):
    return _matched(stack(z),t,angle,d.K*S,d.m,*d.factors,d.h,d.nu,d.detune)
def angle_rows(z,t,d,Y,actual=True,size=None,rad=9.,step=.16,cut=32.,resid=32.):
    K=templates(z,t,d)
    i,lam,q,u=propose(z,t,d,Y,size,rad,step,cut)
    E,V,B=base_state(z[i],t[i],d,lam)
    r=u-E-B
    P=np.linalg.inv(V)
    g=q-2.*log(2.*pi)-.5*np.linalg.slogdet(V)[1]
    norm=inner(r,mv(P,r))
    a0=g-.5*inner(r+B,mv(P,r+B))
    h=g-.5*norm
    idx=np.r_[0,np.flatnonzero(np.diff(i))+1]
    if len(idx)!=len(Y):raise ValueError('missing angular candidates')
    ll=np.logaddexp.reduceat(h,idx)
    ll0=np.logaddexp.reduceat(a0,idx)
    if not np.isfinite(ll).all():raise ArithmeticError('nonfinite')
    keep=(h>=ll[i]-resid)
    w=i[keep]
    F=contraction(K[w],P[keep],r[keep])
    if actual:
        V2,T=micro(z[w],t[w],d,lam[keep],True)
        if abs(V2-V[keep]).max()>1.e-6:raise ArithmeticError('tangent covariance')
        F=np.column_stack([F,contraction(T,P[keep],r[keep])])
    lq=h[keep]-ll[w]
    return dict(ll=ll,ll0=ll0,count=np.bincount(w,minlength=len(Y)),
                prob=np.exp(lq),F=F,tot=np.bincount(i,minlength=len(Y)))
def posterior(z,t,d,Y,batch=64,**kw):
    if Y.ndim!=2 or Y.shape[1]!=4:raise ValueError('one endpoint per row')
    chunks=[]
    for j in range(0,len(z),batch):
        h=slice(j,j+batch)
        chunks.append(angle_rows(z[h],t[h],d,Y[h],**kw))
    a=join(chunks)
    assert np.isfinite(a['F']).all()
    assert a['count'].min()>0 and abs(average(a,np.ones(len(a['prob'])))-1.).max()<1.e-9
    return a
def average(a,y):
    idx=np.r_[0,a['count'].cumsum()[:-1]]
    p=a['prob']
    return np.add.reduceat(y*p.reshape((len(p),)+(1,)*(y.ndim-1)),idx)
def odd(a,x):
    return a['ll'][:,None]+np.log(average(a,1.+np.tanh(np.clip(x,-15.,15.))))
def probe(a,bb=(.5,1.,1.5)):
    vals=[a['ll0'],a['ll']]
    keys=['first','second']
    for j,key in enumerate(('slow','thermal','bridge','angle')[:a['F'].shape[1]]):
        for u in bb:
            vals.append(odd(a,u*clipped(a['F'][:,j:j+1]))[:,0]);keys.append(key+str(u))
    return keys,np.column_stack(vals)
def check(n=8):
    rows=[]
    for j,k in enumerate('ABCDEGH'):
        d=DESIGNS[k]
        b=holdout(d,3970100000+10000*j,n)
        z=b['z'];t=b['t'];Y=b['end'][:,0]
        a=posterior(z,t,d,Y)
        if d.nu>0.:
            u=posterior(z,t,d,Y,cut=0.,size=2*mesh(d),rad=11.,batch=4)
        else:u=posterior(z,t,d,Y,cut=0.)
        names,x=probe(a);y=probe(u)[1]
        err=abs(x-y).max()
        row=dict(group=k,mean=a['count'].mean(),initial=a['tot'].mean(),max=err,avg=abs(x-y).mean())
        assert err<1.e-6,row
        print(row,flush=True);rows.append(row)
    save('skew_angle_check',rows)
def pilot(worker=0,total=1,n=2048,groups='ABCDEFG'):
    for j,k in enumerate(groups):
        if j%total!=worker:continue
        d=DESIGNS[k]
        s=3970200000+10000*'ABCDEFGH'.index(k)
        b=holdout(d,s,n)
        z=b['z'];t=b['t'];Y=b['end'][:,0]
        t0=time.perf_counter()
        a=posterior(z,t,d,Y)
        dt=time.perf_counter()-t0
        dump(ROOT/'skew_pilot_cache'/f'angles_{k}.npz',dict(Y=Y,s=s,**a))
        names,x=probe(a)
        q=guarded(x,Y)
        rows=[]
        print(k,round(dt,2),a['count'].mean(),flush=True)
        for i,name in enumerate(names):
            v=q[:,i]-q[:,1]
            rows.append(dict(group=k,n=n,method=name,mean=v.mean(),se=v.std(ddof=1)/sqrt(n),
                         raw=(x[:,i]-x[:,1]).mean(),elapsed=dt,angles=a['count'].mean(),initial=a['tot'].mean()))
            if i<2 or name.endswith('1.0'):print(name,round(v.mean()*1000,5),round(v.std()/sqrt(n)*1000,5),flush=True)
        save('skew_pilot_'+k,rows)
if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:pilot(*map(int,sys.argv[1:4]),*sys.argv[4:])
