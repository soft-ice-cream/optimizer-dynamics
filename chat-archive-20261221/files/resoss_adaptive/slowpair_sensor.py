"""Finite amplitude and sensor orbits: exact discrete posterior conditional on each pool."""
from slowpair import *
from math import exp,log
@njit
def _mean(z,w,d,R,r,sx,nodes,candidates,scale):
    n,J=z.shape[:2];L=sx.shape[2]
    out=np.empty((n,2))
    for i in range(n):
        p=r[i,0];q=r[i,1]
        X,Y,U,V=R[i,0],R[i,1],R[i,2],R[i,3]
        den1=den2=num1=num2=0.
        hi1=hi2=-1.e300
        t=candidates[i,0]
        for k in range(nodes.shape[1]):
            A=nodes[i,k,0];B=nodes[i,k,1];C=nodes[i,k,2];flag=nodes[i,k,3]
            for s0 in range(L):
                for s1 in range(L):
                    s=sx[i,0,s0];u=sx[i,1,s1]
                    l=f=h=0.
                    for j in range(J):
                        a=s+w[j]*A;b=u+w[j]*B
                        c=w[j]*C
                        g=a+c*p*p;e=b+c*q*q;r12=c*flag*p*q
                        det=a*b+c*(a*q*q+b*p*p)+c*c*p*p*q*q*(1.-flag*flag)
                        x=z[i,j,0];y=z[i,j,1];v=z[i,j,2];w0=z[i,j,3]
                        ti=(e*v-r12*w0)/det;tj=(g*w0-r12*v)/det
                        rx=x/a;ry=y/b
                        l+=log(a*b*det)+x*rx+y*ry+v*ti+w0*tj
                        f+=d[j]*(X*rx+Y*ry+U*ti+V*tj)
                        h+=d[j]*d[j]*(X*X/a+Y*Y/b+(U*U*e+V*V*g-2.*U*V*r12)/det)
                    ll=-.5*l
                    for j in range(candidates.shape[1]):
                        for sg in (-1.,1.):
                            val=sg*candidates[i,j]
                            c=scale*(val-t);v=ll+c*(f-.5*c*h)
                            if v>hi1:
                                a=exp(hi1-v)
                                num1*=a;den1*=a;hi1=v
                            a=exp(v-hi1)
                            den1+=a;num1+=val*a
                            c=scale*(val+t);v=ll+c*(f-.5*c*h)
                            if v>hi2:
                                a=exp(hi2-v)
                                num2*=a;den2*=a;hi2=v
                            a=exp(v-hi2)
                            den2+=a;num2+=val*a
        out[i,0]=num1/den1;out[i,1]=num2/den2
    return out
def sensors(s,n):
    z=.018+.142*grid_orbit((np.sqrt(s)-.018)/.142,n)
    v=z*z
    v[...,0]=s
    return v
def calibrate(d,seed,temp=1,speed=1,clock=2,sensor=4,scheme='sphere'):
    x=d['x'];z=d['proxy'];s=d['V'];t=d['t']
    m=int(d['m']);la=float(d['la']);K=z.shape[1]
    nodes=orbit(d['D'],d['v'],d['shared'],temp,speed,clock)
    candidates=sphere(t,np.random.default_rng(seed),scheme)
    sx=sensors(s,sensor)
    obs,w,trend,b,r,R=mix.frame(z,m,la/K,x=x)
    args=[np.ascontiguousarray(v,dtype=np.float64) for v in (obs,w,trend,R,r,sx,nodes,candidates)]
    out=_mean(*args,b*AMP)
    if not np.isfinite(out).all() or np.max(abs(out))>1.+1.e-10:raise ArithmeticError('Orbit posterior')
    return out
def check():
    from period_store import load
    from modalnet_data import PILOT,pilot_path
    from slowpair_data import take
    vals=[]
    for i,(K,m,la)in enumerate(PILOT):
        d=take(load(pilot_path(i))['train'],slice(26))
        s=3269000000+i*100
        p=calibrate(d,s,2,3,2,1)
        c=control_bundle(d,s)
        error=max(abs(p[:,0]-c['mp']).max(),abs(p[:,1]-c['ma']).max())
        q=calibrate(d,s,1,2,2,3)
        nodes=orbit(d['D'],d['v'],d['shared'],1,2,2)
        sigma=sensors(d['V'],3)
        cand=sphere(d['t'],np.random.default_rng(s))
        v=np.concatenate([basis(d['proxy'],d['x'],np.column_stack([sigma[:,0,a],sigma[:,1,b]]),nodes,m,la)
                         for a in range(3)for b in range(3)],axis=1)
        ref=np.column_stack(conditional_values(v,d['t'],cand,AMP*la/np.sqrt(K)))
        direct=abs(q-ref).max()
        assert max(error,direct)<1.e-10
        vals.append(dict(i=i,K=K,m=m,la=la,old=error,dense=direct))
    save('slowpair_sensor_check',vals)
    print(len(vals),max(max(r['old'],r['dense'])for r in vals))
if __name__=='__main__':check()
