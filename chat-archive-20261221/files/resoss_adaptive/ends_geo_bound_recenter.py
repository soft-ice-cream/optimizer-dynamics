"""Within-period recentering of the endpoint proposal.

Condition on all innovation directions orthogonal to the eight instantaneous
linear readout and endpoint directions. Re-evaluate a true nonlinear period
at the conditional mean of the visible directions, then update the Gaussian
conditional density using this offset. The offset depends *only* on the
orthogonal residual, so its normalizing constant is known exactly.
"""
from common import np
from math import sqrt,sin,cos,atan2,exp,pi
from period_core import njit,S,quadrature
from period_bounded import derivatives
from posterior_gate import AMP
import ends_geo_bound_flow as flow
import ends_geo_bound_chart as chart

@njit
def _solve8(A,x,z):
    # Overwrite A by its lower factor.
    for i in range(8):
        for j in range(i+1):
            t=A[i,j]
            for k in range(j):t-=A[i,k]*A[j,k]
            if i==j:
                if not t>0.:raise ArithmeticError('Singular period response.')
                A[i,i]=sqrt(t)
            else:A[i,j]=t/A[j,j]
        s=x[i]
        for j in range(i):s-=A[i,j]*z[j]
        z[i]=s/A[i,i]
    for i in range(7,-1,-1):
        t=z[i]
        for j in range(i+1,8):t-=A[j,i]*z[j]
        z[i]=t/A[i,i]

@njit
def _shift(resp,i,k,h,xi,clk,alpha,beta,xout,cout):
    v0=0.
    for s in range(S):
        for l in range(2):
            u=v=0.
            for j in range(2*l,2*l+2):
                u+=resp[i,k,0,0,j,s]*alpha[j]+resp[i,k,0,1,j,s]*beta[j]
                v+=resp[i,k,1,0,j,s]*alpha[j]+resp[i,k,1,1,j,s]*beta[j]
            xout[l,s]=xi[l,s]+sqrt(h[l]*h[l+2])*u
            if h[6]>.5:
                if l==0:v0=v
                else:
                    c=clk[0,s]+h[5]*(v0+v)
                    cout[0,s]=c;cout[1,s]=c
            else:cout[l,s]=clk[l,s]+h[5]*v

@njit
def _exact(x,h,xi,clk,m,eps,phase,next_phase,rho,sign,first,coef,Y,X):
    dt=eps/S
    q=np.empty(2);p=np.empty(2);g=np.empty(2);b=np.empty(2)
    for l in range(2):
        q[l]=sqrt(2.)*x[2*l]*cos(x[2*l+1])
        p[l]=-sqrt(2.)*x[2*l]*sin(x[2*l+1])
        g[l]=exp(-2.*h[2+l]*dt)
        b[l]=sqrt(h[l]*(1.-g[l]*g[l]))
    Y[:]=0.
    for s in range(S):
        v=derivatives(q[0],q[1],m)
        half=.5 if first and s==0 else 1.
        for l in range(2):
            Y[2*l]+=coef[l,0,s]*q[l]
            Y[2*l+1]+=coef[l,1,s]*q[l]
            vel=1. if l==0 else float(m)
            a=2.*pi*vel/S+(h[4]*dt if l==1 else 0.)+sqrt(dt)*vel*h[5]*clk[l,s]
            pm=g[l]*(p[l]-sign*AMP*dt*half*v[l])+b[l]*xi[l,s]
            old=q[l];q[l]=cos(a)*old+sin(a)*pm
            p[l]=cos(a)*pm-sin(a)*old
    for l in range(2):
        z=Y[2*l];w=Y[2*l+1]
        c=cos(phase[l]);s=sin(phase[l])
        Y[2*l]=c*z+s*w
        Y[2*l+1]=phase[l]+(c*w-s*z)/rho[l]
        X[2*l]=sqrt(.5*(q[l]**2+p[l]**2))
        d=atan2(-p[l],q[l])-next_phase[l]
        X[2*l+1]=next_phase[l]+atan2(sin(d),cos(d))

@njit
def _center(x,h,i,k,xi,clk,sign,m,eps,r,phase,mom,resp,coef,mean,mu,V,Q,A,d,
            H,U,step,move,ex,ec,first,last):
    # Remove the observable 8-dimensional subspace of the innovations.
    P=np.empty((8,8));w=np.empty(8);z=np.empty(8)
    a=np.empty(4);b=np.empty(4);u=np.empty(4)
    for j in range(4):
        w[j]=H[j];w[4+j]=U[j]
        u[j]=mu[j]-x[j]
        l=j//2
        heat=h[l]*h[l+2]
        for v in range(4):
            speed=h[5]**2 if h[6]>.5 or l==v//2 else 0.
            P[j,v]=heat*mom[i,k,0,j,v,0]+speed*mom[i,k,0,j,v,1]
            P[4+j,4+v]=heat*mom[i,k,1,j,v,0]+speed*mom[i,k,1,j,v,1]
            P[4+j,v]=heat*mom[i,k,2,j,v,0]+speed*mom[i,k,2,j,v,1]
            P[v,4+j]=P[4+j,v]
    _solve8(P,w,z)
    flow._solve(V,u,a)
    if not last:
        flow._solve(Q,d,b)
        for j in range(4):
            for v in range(4):b[j]-=A[v,j]*a[v]
    else:b[:]=0.
    for j in range(4):
        a[j]-=z[j];b[j]-=z[4+j]
    _shift(resp,i,k,h,xi,clk,a,b,ex,ec)
    flow._innov(resp,i,k,h,ex,ec,a,b)
    _exact(x,h,ex,ec,m,eps,phase[i,k],phase[i,k if last else k+1],
           r[i,k],sign,first,coef,step,move)
    for j in range(4):
        y=x[j]+mean[0,j]+a[j]
        step[j]=y-step[j]
        move[j]=(y+mean[1,j]+b[j]-move[j])if not last else 0.

@njit
def _run(owner,slots,obs,r,phase,mom,resp,m,eps,mean,scale,mu,V,Q,A,d,xi,clk,eta,x0,
         plant,signs,coef,rate):
    n=len(owner);K=obs.shape[1]
    adj=np.zeros(n);errs=np.zeros(n)
    x=np.empty(4);y=np.empty(4);step=np.empty(4);move=np.empty(4)
    H=np.empty(4);U=np.empty(4)
    e=np.empty(4);a=np.empty(4);b=np.empty(4);z=np.empty(4)
    alpha=np.empty(4);beta=np.empty(4)
    ex=np.empty((2,S));ec=np.empty((2,S))
    for p in range(n):
        i=owner[p];h=slots[p]
        for j in range(4):
            x[j]=x0[p,j]
            a[j]=x[j]-mu[p,0,j]
        score=flow._half_norm(V[p,0],a,z)
        for k in range(K):
            last=k+1==K
            flow._innov(resp,i,k,h,xi[p,k],clk[p,k],H,U)
            _center(x,h,i,k,xi[p,k],clk[p,k],signs[p],m,eps,r,phase,mom,resp,coef,
                    mean[p,k],mu[p,k],V[p,k],Q[p,k],A[p,k],d[p,k],
                    H,U,step,move,ex,ec,k==0,last)
            for j in range(4):
                step[j]*=rate;move[j]*=rate
                b[j]=d[p,k,j]+move[j]-step[j]if not last else 0.
            for j in range(4):
                u=mu[p,k,j]-x[j]+step[j]
                if not last:
                    for l in range(4):u-=A[p,k,j,l]*(move[l]-step[l])
                a[j]=u
            score-=flow._half_norm(V[p,k],a,z)
            if not last:
                score+=flow._half_norm(Q[p,k],d[p,k],z)-flow._half_norm(Q[p,k],b,z)
            if not plant:
                for j in range(4):
                    e[j]=scale[p,k,j]*eta[p,k,0,j]
                    if not last:
                        v=0.
                        for l in range(j+1):v+=V[p,k+1,j,l]*eta[p,k,1,l]
                        b[j]-=U[j]-e[j]+v
                for j in range(4):
                    u=obs[i,k,j]-x[j]-mean[p,k,0,j]+step[j]-H[j]-e[j]
                    if not last:
                        for l in range(4):u-=A[p,k,j,l]*b[l]
                    a[j]=u
                flow._solve(V[p,k],a,alpha)
                if not last:
                    flow._solve(Q[p,k],b,beta)
                    for j in range(4):
                        for l in range(4):beta[j]-=A[p,k,l,j]*alpha[l]
                else:beta[:]=0.
                for j in range(4):e[j]+=scale[p,k,j]**2*(alpha[j]-beta[j])
                _shift(resp,i,k,h,xi[p,k],clk[p,k],alpha,beta,xi[p,k],clk[p,k])
                flow._innov(resp,i,k,h,xi[p,k],clk[p,k],H,U)
            for j in range(4):
                u=obs[i,k,j]-x[j]-mean[p,k,0,j]-H[j]+step[j]
                score+=.5*(u/scale[p,k,j])**2
                if not plant:errs[p]=max(errs[p],abs(u-e[j])/scale[p,k,j])
                if not last:
                    pred=x[j]+mean[p,k,0,j]+mean[p,k,1,j]+H[j]+U[j]
                    b[j]=mu[p,k+1,j]-pred+move[j]
            if not last:
                score+=flow._half_norm(V[p,k+1],b,z)
                flow._coupled(x,h,xi[p,k],clk[p,k],m,eps,phase[i,k+1],y,signs[p],k==0)
                for j in range(4):x[j]=y[j]
        adj[p]=score
    return adj,errs

def run(state,owner,slots,sign,b,xi,clk,eta,x0,plant,rate=1.):
    p=state['p']
    return _run(owner,slots,p['obs'],p['r'],p['phase'],state['G'][0],state['U'],
                state['m'],state['eps'],*b[1:],xi,clk,eta,x0,plant,sign,quadrature(state['m']),rate)
