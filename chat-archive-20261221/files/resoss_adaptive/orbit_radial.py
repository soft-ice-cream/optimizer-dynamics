"""A strict benefit of learning even clock harmonics in the actual finite-kick model.

The weak-damping limit below keeps the temperature, the number of periods and
the clock diffusion fixed. The finite-damping simulations are only a check of
the analytic result. The prediction integral sees Y and the known design only.
"""
from orbit_harmonic import *
from coframe_system import cos,sin,pi,sqrt
from math import atan2,exp,log
from scipy.special import roots_hermitenorm
def gates(x,J=3):return basis(np.asarray(x),J-1)@fejer(J)
def radial(K,s,J=3):
    n=K*S;p=np.arange(n)/n;ang=(4.*np.pi/S)*np.arange(n)
    D=1.-np.mean(np.cos(ang)*np.exp(-2.*s*s*p))
    prob=[];mom=[]
    for r in range(J):
        H=np.exp(-2.*r*r*s*s)
        a=np.exp(-2.*s*s*(r*r+(2.*r+1.)*p))
        b=np.exp(-2.*s*s*(r*r-(2.*r-1.)*p))
        m=(H-.5*np.mean(phasor(ang)*a+phasor(-ang)*b))/D
        if r==0:prob=[H];mom=[m.real]
        else:
            prob.extend([H,0.]);mom.extend([m.real,m.imag])
    F=fejer(J)
    prob=np.array(prob)@F
    v=np.array(mom)@F/prob
    limit=.5*prob@(v-1.-np.log(v))
    return D,prob,v,limit
def quadrature(K,s,J=3):
    n=K*S;p=np.arange(n)/n;ang=(4.*np.pi/S)*np.arange(n)
    lam,w=roots_hermitenorm(max(256,int((3.*J*s)**2*2.)))
    w/=np.sqrt(2.*pi);lam*=s
    v=1.-np.mean(np.cos(ang[None]+2.*lam[:,None]*p)*np.exp(-2.*s*s*p*(1.-p)),1)
    W=gates(lam,J);prob=w@W
    return w@v,prob,(w*v)@W/(prob*(w@v))
def checks():
    r=[]
    for K in (1,2,4,8):
        for s in (.1,.25,.5,.75,1.,1.25,1.5,2.,3.,4.):
            a,p,v,t=radial(K,s)
            b,q,u=quadrature(K,s)
            err=max(abs(a-b),abs(p-q).max(),abs(v-u).max(),abs(p@v-1.))
            assert err<2.e-11 and v[1]<v[2] and t>0.,(K,s,err,t,v)
            row=dict(K=K,s=s,D=a,p0=p[0],p1=p[1],p2=p[2],v0=v[0],v1=v[1],v2=v[2],bound=t,err=err)
            r.append(row)
    save('orbit_radial_moments',r)
    for a in r[:10]:print(*[round(a[k],9)for k in ('s','v0','v1','v2','bound')])
@njit
def _angular(Y,s,omega,delta,R,bound,scale,shift,W,m,intercept,slope):
    # Center at the first mode of the observed point, absorbing aliases.
    # Same width, same mesh for every alias. Density ratios cancel the volume.
    n=len(Y)
    res=np.empty((n,5));eps=omega*delta;M=round(R/delta)
    inv=(len(shift)-1)/(2.*bound)
    for i in range(n):
        x,y,r,l=Y[i]
        angle=atan2(y,x)
        top=-1.e300
        q0=0.;e0=0.;g0=0.;z0=0.;edge=0.;moment=0.
        for k in range(-3,4):
            phi0=angle+2.*pi*k
            for j in range(-M,M+1):
                phi=phi0+j*eps
                if abs(phi)>=bound:continue
                u=(phi+bound)*inv
                t=int(u);a=u-t
                v0=cos(phi)*x+sin(phi)*y-((1.-a)*shift[t,0]+a*shift[t+1,0])
                v1=-sin(phi)*x+cos(phi)*y-((1.-a)*shift[t,1]+a*shift[t+1,1])
                v2=cos(m*phi)*r+sin(m*phi)*l-((1.-a)*shift[t,2]+a*shift[t+1,2])
                v3=-sin(m*phi)*r+cos(m*phi)*l-((1.-a)*shift[t,3]+a*shift[t+1,3])
                d=(phi/s)**2
                for h in range(4):
                    y0=W[h,0]*v0+W[h,1]*v1+W[h,2]*v2+W[h,3]*v3
                    d+=y0*y0
                c=-.5*d
                if c<top-70.:continue
                if c>top:
                    w=exp(top-c)
                    q0*=w;g0*=w;z0*=w;e0*=w;edge*=w;moment*=w
                    top=c
                w=exp(c-top)
                if abs(j)>=M-1:edge+=w
                X=(v0/scale)**2
                g=0.;z=0.
                for h in range(3):
                    # (1+2 cos(2 phi-2 pi h/3))^2/9 exactly for J=3.
                    weight=(1.+2.*cos(2.*phi-2.*pi*h/3.))**2/9.
                    a0=intercept[h]+X*slope[h]
                    g+=weight*a0
                    if h==1:q0-=w*weight*(X-1.)
                    if h==2:q0+=w*weight*(X-1.)
                    z+=weight*exp(a0)
                e0+=w;z0+=w*z;g0+=w*g;moment+=w*X
        res[i,0]=g0/e0
        res[i,1]=log(z0/e0)
        res[i,2]=edge/e0
        res[i,3]=moment/e0
        res[i,4]=q0/e0
    return res
def local(Y,z,d,a,v,delta=.6,R=16.,meshcount=24000):
    s=clock_std(d);W=a['W'][0];L=a['L'][0]
    width=1./np.linalg.norm(W@stack(1j*d.freq*z))
    lower=-14.
    x=np.linspace(lower,-lower,meshcount+1)
    curve=fast_curve(d,x)@a['D'][0].T+stack(a['last'])[0]+a['bias'][0]
    assert R*width<pi
    return _angular(Y,s,width,delta,R,-lower,np.linalg.norm(L[0]),curve,W,d.m,-.5*np.log(v),.5- .5/v)
def analytic_control(X,x,v):
    f=gates(x)
    return (f@(-.5*np.log(v)))+X*X*(f@(.5-.5/v))
def trial(gamma,s,K,m,count,seed):
    D,p,v,limit=radial(K,s)
    d=Spec(m=m,K=K,nu=s,tau=1.,heat=1.,gamma=(gamma,gamma),detune=0.)
    z=np.array([1.,.65],complex)
    t=np.array([0.,0.])
    g,a=input_data(z[None],t[None],d)
    values0=[]
    for j in range(0,count,8192):
        n=min(count-j,8192)
        e,c=draws(n,d,seed+j//8192)
        q=physical(np.tile(z,(n,1)),np.tile(t,(n,1)),e,c,d)
        raw=q['heat'][:,:,0].sum(1).real/(d.factors[1][0]*sqrt(K*S*D)/2.)
        Y=stack(q['end'])
        h=local(Y,z,d,a,v)
        assert (h[:,1]-h[:,0]).min()>-1.e-10
        if j==0:
            subset=np.unique(np.r_[np.arange(min(192,n)),h[:,2].argmax(),h[:,3].argmax(),abs(h[:,0]).argmax()])
            chk=local(Y[subset],z,d,a,v,.3,22.,48000)
            err=abs(chk[:,:2]-h[subset,:2]).max()
        control=analytic_control(raw,q['phi'][:,-1],v)
        values0.append(np.column_stack([h[:,:4],control]))
    y=np.concatenate(values0)
    row=dict(K=K,m=m,s=s,gamma=gamma,n=count,bound=limit,seed=seed,edge=y[:,2].max(),err=err,second=y[:,3].mean())
    for i,key in enumerate(('em','gain')):
        q=y[:,i]
        x=q-y[:,4]+limit
        row[key+'_raw']=q.mean()
        row[key+'_raw_se']=q.std(ddof=1)/sqrt(count)
        row[key]=x.mean()
        row[key+'_se']=x.std(ddof=1)/sqrt(count)
    row['plus']=(y[:,1]-y[:,0]).mean()
    assert np.isfinite(y).all()
    return row
def main(count=32768):
    checks()
    r=[]
    for j,(K,m,s)in enumerate(((1,3,1.),(1,2,.75),(2,3,1.5))):
        for gamma in (.003,.0003,.00003,.000003,.0000003):
            t=time.perf_counter()
            u=trial(gamma,s,K,m,count,3961000000+j*10000)
            print(K,m,s,gamma,*['%.5g'%u[k] for k in ('bound','em','em_se','gain','gain_se','edge','err')],
                round(time.perf_counter()-t,3),flush=True)
            r.append(u)
    save('orbit_radial_test',r)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
