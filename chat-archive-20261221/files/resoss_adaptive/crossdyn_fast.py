"""Single-direction supervision using one filter for all parameter values.
This is an acceleration check. Formal networks used crossdyn.polynomials_at_fixed_noise.
"""
from crossdyn import *
from crossdyn import _fields,_clock,_heat

@njit
def _slope(g,b,scale,tr,v,du):
    # t derivative of -change(t), holding u, c, Y and all directions fixed.
    k,s=tr.shape[:2]
    val=dq=dp=0.
    for l in range(k):
        speed=scale*v[l]
        for j in range(s):
            x=tr[l,j]
            val+=x[5]*(x[6]*dq+x[7]*dp)
            c=x[0];sn=x[1]
            y=g*x[3]+b*x[4]
            q=c*x[2]+sn*y;p=c*y-sn*x[2]
            z=g*dp+b*du[l,j]
            dq,dp=c*dq+sn*z+speed*p,c*z-sn*dq-speed*q
    return val

@njit
def _fast(q0,p0,F,gamma,d,nu,sig,clock,theta,tau,sd,C,y,tr,v,skip):
    n,k,s=tr.shape[:3]
    store=np.empty((k,s,12));up=np.empty((k,2,9))
    uh=np.empty((k,s));du=np.empty((k,s));minus=np.empty((k,s))
    covq=np.empty((k,s));covp=np.empty((k,s));w=np.empty((k,s))
    out=np.empty((n,6))
    h=tau/(k*s)
    for i in range(n):
        g=exp(-2.*gamma[i]*h);b=sqrt(F[i]*(1.-g*g))
        scale=sqrt(h)*nu[i]
        alpha=sd*sqrt(h)/nu[i]
        ell=_fields(q0[i],p0[i],g,b,sig[i],scale,y[i],C,tr[i],v[i],store,up,uh,du,covq,covp)
        u=tr[i,:,:,4]
        cv=cs=vs=D=0.
        for l in range(k):
            for j in range(s):
                c=clock[i,l,j]
                cv+=c*v[i,l];cs+=c;vs+=v[i,l]
                r=tr[i,l,j,5]
                D+=r*r
                minus[l,j]=u[l,j]-r
        prior=cv+alpha*(d[i]-alpha*cs)/(1.+k*s*alpha*alpha)*vs
        H,center,P0=_heat(g,b,C,tr[i],u,up,uh,covq,covp,w)
        _,_,P1=_heat(g,b,C,tr[i],minus,up,uh,covq,covp,w)
        v0=v1=0.
        if not skip:
            v0=_clock(g,b,scale,C,tr[i],v[i],u,up,uh,du)
            v1=_slope(g,b,scale,tr[i],v[i],du)
        a=H+center+prior-ell
        r=-D+P0-v0
        t=P1-P0+v1
        out[i,0]=H;out[i,1]=D
        out[i,2]=a;out[i,3]=r;out[i,4]=t
        out[i,5]=a+theta[i]*(r+theta[i]*t)
    return out
def fast(data,theta,law,tau=TAU,sd=SIGMA_DET):
    t=np.broadcast_to(theta,(len(data[0]),)).copy().astype(float)
    y,tr,peak=simulate(data,t,law,tau,sd,True)
    none=(law=='rayleigh')
    if none:v=np.zeros(y.shape)
    else:v=np.ascontiguousarray(directions(y,data,law,tau,sd)[...,1])
    z=_fast(*data[:7],data[8],t,tau,sd,C,y,tr,v,none)
    if not np.isfinite(z).all():raise ArithmeticError('Nonfinite fast label')
    return y,z[:,5],peak,dict(chart=z[:,:2],coef_joint=z[:,2:5])

def check():
    import crossdyn_analytic as ca
    rows=[]
    for j,law in enumerate(LAW):
        for u,(k,tau,sd) in enumerate(((4,.24,0.),(16,.96,.6),(28,1.68,1.),(16,.96,1.2))):
            start=1848000000+j*10000+u*100
            d=draws(256,start,k=k)
            if u==3:
                d[0][:]=4.5;d[1][:]=-2.75
            t=np.random.default_rng(start+1).uniform(-1.,1.,len(d[0]))
            y,z,p,a=polynomials_at_fixed_noise(d,t,law,tau,sd)
            y1,z1,p1,b=fast(d,t,law,tau,sd)
            err=dict(y=np.max(abs(y-y1)),peak=np.max(abs(p-p1)),label=np.max(abs(z['joint']-z1)),
                     hd=np.max(abs(a['chart']-b['chart'])),coef=np.max(abs(a['coef_joint']-b['coef_joint'])))
            if max(err.values())>1.e-8:raise ArithmeticError('Accelerated labels disagree')
            rows.append(dict(law=law,k=k,sd=sd,stress=u==3,**err))
    save('crossdyn_fast_check',rows)
    print('max errors',{key:max(r[key] for r in rows)for key in err},flush=True)

def sample(start,law,key):
    from crossdyn_analytic import working,integrated
    from crossdyn_base import reference
    pieces=[]
    n=8192 if key=='direct4' else 2048
    for j in range(0,n,256):
        d=draws(256,start+j//256)
        z=np.random.default_rng(start+1000+j//256).normal(size=256)
        t,jac=coupling(z,AMP)
        if key in ('direct','direct4'):
            y=simulate(d,t,law)[0]
            target=np.column_stack([t,(3.*t*t-1.)*.5])
        elif key=='latent':
            y,tr,_=simulate(d,t,law,track=True)
            g=tr[...,5];u=tr[...,4]
            H=(g*u).sum((1,2));D=(g*g).sum((1,2))
            x,w=np.polynomial.legendre.leggauss(64)
            w=np.log(w)+x*(H[:,None]-.5*D[:,None]*x)
            w=np.exp(w-w.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
            target=w@np.column_stack([x,.5*(3.*x*x-1.)])
        else:
            if key=='full':
                y,_,_,a=polynomials_at_fixed_noise(d,t,law)
            elif key=='fast':
                y,_,_,a=fast(d,t,law)
            else:raise KeyError(key)
            a['conditioning']=working(y,law,teacher=tuple(d[k] for k in (0,1,2,3,5,6)))
            target=integrated(a)
        features=working(y,law)
        base=reference(y,law)
        pieces.append(np.column_stack([features,target,base]))
    return np.concatenate(pieces)

def bench():
    from crossdyn_base import reference
    from crossdyn_analytic import working
    rows=[];summary=[]
    methods=['direct','direct4','latent','full','fast']
    for j,law in enumerate(LAW):
        seed=1849000000+j*100000
        for key in methods:sample(seed,law,key)
        g=np.random.default_rng(seed+5000)
        for cycle in range(2):
            order=g.permutation(methods)
            for y in range(len(methods)):
                u=cycle*len(methods)+y
                s=seed+10000+u*2000
                result={}
                for key in np.roll(order,y):
                    tic=time.perf_counter()
                    value=sample(s,law,key)
                    elapsed=time.perf_counter()-tic
                    rows.append(dict(law=law,seed=s,u=u,key=key,n=len(value),seconds=elapsed))
                    result[key]=value
                assert np.max(abs(result['full']-result['fast']))<1.e-9
                for key in methods:
                    assert np.array_equal(result[key][:2048,:18],result['fast'][:,:18])
                    assert np.array_equal(result[key][:2048,20:],result['fast'][:,20:])
                print(law,u,[(r['key'],round(r['seconds'],3))for r in rows[-len(methods):]],flush=True)
            save('crossdyn_timing',rows)
        for key in methods:
            sec=lambda nm:np.array([r['seconds'] for r in rows if r['key']==nm and r['law']==law])
            v=sec(key)
            summary.append(dict(law=law,key=key,median=np.median(v),minimum=v.min(),maximum=v.max(),
                                relative_fast=np.median(v/sec('fast'))))
    save('crossdyn_time_summary',summary)
if __name__=='__main__':
    check()
    if '--bench' in sys.argv:bench()
