"""Microstep Cartesian Gaussian approximation with tabulated reference trajectories.
Known phase of the carrier only. Unknown working coefficients are fitted to null records.
"""
from graphchallenge_rawmix import *
from graphchallenge_tensor import evaluate
from math import exp
S=2*P
@njit
def _cart(f,obs,noise,D,V,G,T,nbr,drift,v0):
    B,N,H=obs.shape
    k=N+1
    si=sin(2.*pi/S);co=cos(2.*pi/S)
    start=sqrt(2.)
    columns=np.empty((2,k))
    result=np.empty(k)
    Q=np.empty((k,k))
    out=np.empty((B,N,N,N))
    ldet=np.zeros((B,N))
    damp=exp(-2.*G/S)
    b2=(D/G)*(1.-damp*damp)
    rate=exp(-.5*drift*V/S)
    aq=rate*co;ap=rate*si*damp;bq=-rate*si;bp=rate*co*damp
    for b in range(B):
        for i in range(N):
            columns.fill(0.)
            xx=v0;xp=0.;pp=v0
            Q.fill(0.)
            total=0.
            for t in range(H):
                sig=xx+P*noise[b,i]
                if sig<=0.:raise ArithmeticError('Bad predicted variance')
                total+=log(sig)
                u=xx/sig;v=xp/sig
                pp-=xp*v;xp-=xp*u;xx-=xx*u
                for j in range(k):
                    err=(obs[b,i,t] if j==0 else 0.)-columns[0,j]
                    columns[0,j]+=u*err;columns[1,j]+=v*err
                    result[j]=err
                    for m in range(j+1):Q[j,m]+=result[m]*(err/sig)
                if t+1==H:break
                ri=start*f[b,i,t,0]
                sn=f[b,i,t,2];cs=f[b,i,t,3]
                for l in range(2):
                    sn,cs=co*sn+si*cs,co*cs-si*sn
                    dq=-ri*sn;dp=-ri*cs
                    a0=aq*xx+ap*xp;a1=aq*xp+ap*pp
                    a2=bq*xx+bp*xp;a3=bq*xp+bp*pp
                    xx=aq*a0+ap*a1+b2*si*si+V*dq*dq/S
                    xp=bq*a0+bp*a1+b2*si*co+V*dq*dp/S
                    pp=bq*a2+bp*a3+b2*co*co+V*dp*dp/S
                    for j in range(k):
                        x=columns[0,j];p=columns[1,j]
                        if j>=2:
                            m=nbr[i,j-2]
                            z=f[b,m,t,4]
                            if l:z=z*co-si*f[b,m,t,0]*f[b,m,t,2]
                            p-=start*DT*z/S*(.5 if t==0 and l==0 else 1.)
                        columns[0,j]=aq*x+ap*p
                        columns[1,j]=bq*x+bp*p
                    columns[0,1]+=dq/S;columns[1,1]+=dp/S
            for j in range(k):
                for m in range(j):Q[m,j]=Q[j,m]
            scale=T/(1.+T*Q[1,1])
            ldet[b,i]=total+log(1.+T*Q[1,1])
            for j in range(N):
                m=j+(1 if j>0 else 0)
                for l in range(N):
                    r=l+(1 if l>0 else 0)
                    out[b,i,j,l]=-.5*(Q[m,r]-scale*Q[m,1]*Q[1,r])
    return out,ldet
def coeffs(z,cal,d,v,drift=.0,v0=1.):
    G=cal['gamma']*(1.+.5*(d/cal['heat']-1.))
    return _cart(*z,d,v,G,cal['dtune'],pairs(z[1].shape[1])[0],drift,v0)
def tensor(y,cal,*,blend=.15,high=0.,drift=.0,v0=1.):
    z=measurements(y,blend=blend,high=high)
    out=[]
    for d,v,w in prior_grid(cal):
        q,det=coeffs(z,cal,d,v,drift,v0)
        q[...,0,0]+=w-.5*det
        out.append(q)
    F=np.stack(out,2)
    F[...,0,0]-=logsumexp(F[...,0,0],axis=2,keepdims=True)
    return F[:,:,None]
def dev():
    rows=[]
    for i in (1,3,2,0):
        tr,y,t=observations(i,start=1887600000,ntr=640,ntest=640)
        cal=calibration(tr)
        for k,b,v,h in [('polar',.15,0.,0.),('cart',.15,0.,0.),('damped',.15,1.,0.),
                        ('half',.15,.5,0.),('unsmoothed',0.,0.,0.),('sub',.15,.0,.0005)]:
            tic=time.perf_counter()
            if k=='polar':F=np.concatenate([tables(y[j:j+96],cal)[:,:,None]for j in range(0,len(y),96)])
            else:F=np.concatenate([tensor(y[j:j+96],cal,blend=b,drift=v,high=h)for j in range(0,len(y),96)])
            for a in (1.,.97,.94):
                pred=fastbp(evaluate(F,a),5)
                rows.append(dict(i=i,model=k,scale=a,**metric(t,pred)))
            print(i,k,round(time.perf_counter()-tic,2),[round(float(x['loss']),6)for x in rows[-3:]],flush=True)
            save('graphchallenge_cart_dev',rows)
if __name__=='__main__':dev()
