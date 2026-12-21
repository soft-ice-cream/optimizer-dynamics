"""Independent dense Gaussian-null coordinates plus finite-difference weak identities."""
from crossdyn import *
from scipy.stats import norm

def chart(d,tau,sd,omega):
    q,p,F,gam,det,nu,sig,xi,c,eta=d
    k,s=c.shape
    n=k*s
    h=tau/n
    b=np.sqrt(-F*np.expm1(-4.*h*gam))
    g=np.exp(-2.*gam*h)
    ang=2.*np.pi/s+sd*det*h+np.sqrt(h)*nu*(c+omega[:,None])
    mat=np.eye(n+2*k+1)
    Q=mat[:n].copy()
    P=mat[:n].copy()
    w=q*mat[0];v=p*mat[0]
    for j,a in enumerate(ang.flat):
        Q[j],P[j]=w,v
        u=g*v+b*mat[1+j]
        w,v=np.cos(a)*w+np.sin(a)*u,np.cos(a)*u-np.sin(a)*w
    grid=np.arange(0,s,2)
    H=np.kron(np.eye(k),np.stack([np.cos(2.*np.pi*grid/s),-np.sin(2.*np.pi*grid/s)])*np.sqrt(2.)/len(grid))
    origin=H@Q[::2]+sig*mat[n+1:]
    rhs=origin[:,1:]
    G=rhs@rhs.T
    gain=np.linalg.solve(G,rhs).T
    return Q,P,origin[:,0],rhs,G,gain,np.eye(n+2*k)-gain@rhs

def dense(d,t,law,tau,sd,y,tr,v):
    k,s=d[7].shape
    n=k*s;h=tau/n
    obs=y.view(float)
    z=np.r_[tr[:,:,4].flatten(),d[9].ravel()]
    Q,P,o,B,G,L,R=chart(d,tau,sd,np.zeros(k))
    mu=L@(obs-o)
    design=np.r_[1.,z]
    q=Q@design;p=P@design
    yerr=abs(B@z+o-obs).max()
    xerr=max(abs(q-tr[:,:,2].ravel()).max(),abs(p-tr[:,:,3].ravel()).max())
    f=lambda x:x**3/(1.+.25*x*x)**1.5
    fp=lambda x:3.*x*x/(1.+.25*x*x)**2.5
    a,b=LAW[law]
    w=-h*np.exp(-2.*h*d[3])/np.sqrt(-d[2]*np.expm1(-4.*h*d[3]))
    force=lambda q,p:w*(a*f(q)+b*f(p))
    d0=force(q,p)
    J=w*(a*fp(q)[:,None]*Q[:,1:]+b*fp(p)[:,None]*P[:,1:])
    xi=z[:n]-t*d0
    raw=d0@xi
    center=d0@(mu-z)[:n]+np.trace(R[:,:n]@J)
    project=d0@R[:n]@(np.pad(d0,(0,2*k))+J.T@xi)
    vals=dict(path=raw,center=center,project=project,force=raw+center+t*project)
    for j,suffix in enumerate(('','_joint')):
        def move(scale):
            qx,px,offset,m,g,l,r=chart(d,tau,sd,scale*v[:,j])
            new=l@(obs-offset)+r@(z-mu)
            step=np.r_[1.,new]
            q1=qx@step;p1=px@step
            f1=force(q1,p1)
            ell=-.5*(np.linalg.slogdet(g)[1]+(obs-offset)@np.linalg.solve(g,obs-offset))
            tilt=f1@(new[:n]-.5*t*f1)
            return np.array([ell,tilt])
        h0=2.e-4
        e,c=(8.*(move(h0)-move(-h0))-(move(2.*h0)-move(-2.*h0)))/(12.*h0)
        alpha=np.sqrt(h)*sd/d[5]
        rate=v[:,j].repeat(s)
        cv=d[8].ravel()@rate
        reduced=(d[8].ravel()+alpha*d[4])@np.linalg.solve(np.eye(n)+alpha**2,rate)
        for name,value in [('cv',cv),('ell',e),('change',c),('rb',reduced-cv)]:
            vals[name+suffix]=value
    return vals,xerr,yerr

def validate():
    rows=[]
    for j,law in enumerate(LAW):
        for k,sd in ((2,0.),(3,.6),(7,1.2),(16,.6)):
            d=draws(3,1800100000+j*100+k,k=k)
            t=np.array([-.81,0.,.99])
            tau=.06*k
            y,z,peak,b,dir,tr=labels(d,t,law,tau,sd,debug=True)
            for i in range(len(t)):
                vals,xe,ye=dense(tuple(x[i] for x in d),t[i],law,tau,sd,y[i],tr[i],dir[i])
                err={u:abs(b[u][i]-w) for u,w in vals.items()}
                row=dict(law=law,k=k,sd=sd,theta=t[i],xerr=xe,yerr=ye,**err)
                rows.append(row)
                if max(xe,ye,max(err.values()))>1.e-6:raise ArithmeticError(row)
            if law=='rayleigh':assert np.array_equal(z['joint'],z['force'])
            if sd==0.:
                assert np.array_equal(z['dynamic'],z['joint'])
    save('crossdyn_dense_check',rows)
    print({u:max(x[u] for x in rows) for u in rows[0] if u not in ('law','k','sd','theta')},flush=True)

def functional(y):
    # Bounded observables of a single noisy trajectory.
    ang=(y[:,-1]*y[:,0].conj()).imag
    action=abs(y[:,-1])**2
    return np.stack([np.ones(len(y)),np.tanh(ang),np.tanh(action-1.),
                     np.tanh(action-1.)*np.tanh(ang)],-1)

def weak(n=32768):
    details=[];moments=[]
    for j,law in enumerate(LAW):
        bag=[];scores=[]
        names=['path','force','trial','trial_rb','trial_joint']
        for m in range(n//256):
            d=draws(256,1800200000+j*100000+m)
            t=np.random.default_rng(1800201000+j*100000+m).uniform(-1.,1.,size=256)
            y,z,peak,b,_,_=labels(d,t,law,debug=True)
            h=1.e-5
            f=lambda x:functional(simulate(d,x,law)[0])
            der=(f(t+h)-f(t-h))/(2.*h)
            ell=np.column_stack([z[u] for u in names])
            bag.append(functional(y)[:,None,:]*ell[:,:,None]-der[:,None,:])
            scores.append(np.column_stack([ell**2,b['rb_gain'],b['rb']**2]))
        val=np.concatenate(bag);sc=np.concatenate(scores)
        for i,name in enumerate(names):
            for k in range(val.shape[2]):
                d=val[:,i,k]
                se=d.std(ddof=1)/np.sqrt(n)
                details.append(dict(law=law,name=name,observable=k,n=n,err=d.mean(),se=se,z=d.mean()/se))
        for i,name in enumerate(names+['rb_pred','rb_square','rb_observed','rb_gap']):
            if name=='rb_observed':a=sc[:,2]-sc[:,3]
            elif name=='rb_gap':a=sc[:,2]-sc[:,3]-sc[:,5]
            else:a=sc[:,i]
            est,lo,hi=ci(a)
            moments.append(dict(law=law,name=name,n=n,estimate=est,lo=lo,hi=hi))
        print(law,[(r['name'],round(r['estimate'],5)) for r in moments if r['law']==law],flush=True)
    maxabs=max(abs(r['z']) for r in details)
    print('max weak z',maxabs,flush=True)
    if maxabs>5.:raise ArithmeticError('Weak check requires investigation')
    save('crossdyn_weak_check',details)
    save('crossdyn_moments',moments)
if __name__=='__main__':
    validate()
    weak()
