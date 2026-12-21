"""Endpoint proposal with an actual-microstep linearization in eight directions.

The complementary innovations keep their exact standard Gaussian law.
Conditional on that complement the eight visible coordinates have a single,
explicit Gaussian proposal. Its mean and covariance can be refined before
sampling; they may not be fitted to the visible coordinates being scored.
"""
from common import np
from math import sqrt,sin,cos,log,exp,atan2,pi
from period_core import njit,S,quadrature
from period_bounded import derivatives
from posterior_gate import AMP
import ends_geo_bound_flow as flow

@njit
def _chol8(C,L):
    for j in range(8):
        for l in range(j+1):
            a=C[j,l]
            for t in range(l):a-=L[j,t]*L[l,t]
            if j==l:
                if not a>0.:raise ArithmeticError('Singular projection or precision.')
                L[j,j]=sqrt(a)
            else:L[j,l]=a/L[l,l]

@njit
def _lower(L,x,z):
    for j in range(8):
        a=x[j]
        for t in range(j):a-=L[j,t]*z[t]
        z[j]=a/L[j,j]

@njit
def _upper(L,x,z):
    for j in range(7,-1,-1):
        a=x[j]
        for t in range(j+1,8):a-=L[t,j]*z[t]
        z[j]=a/L[j,j]

@njit
def _basis(i,k,h,mom,resp,L,R):
    C=np.empty((8,8));col=np.empty(8)
    for j in range(4):
        l=j//2
        d=h[l]*h[l+2]
        for v in range(4):
            s=h[5]*h[5] if h[6]>.5 or l==v//2 else 0.
            C[j,v]=d*mom[i,k,0,j,v,0]+s*mom[i,k,0,j,v,1]
            C[4+j,4+v]=d*mom[i,k,1,j,v,0]+s*mom[i,k,1,j,v,1]
            C[4+j,v]=d*mom[i,k,2,j,v,0]+s*mom[i,k,2,j,v,1]
            C[v,4+j]=C[4+j,v]
    _chol8(C,L)
    for source in range(2):
        for l in range(2):
            scale=sqrt(h[l]*h[l+2])if source==0 else h[5]
            shared=source==1 and h[6]>.5
            for s in range(S):
                if shared and l==1:
                    for t in range(8):R[source,l,s,t]=R[source,0,s,t]
                    continue
                for j in range(4):
                    a=scale if shared or j//2==l else 0.
                    col[j]=resp[i,k,source,0,j,s]*a
                    col[j+4]=resp[i,k,source,1,j,s]*a
                _lower(L,col,R[source,l,s])

@njit
def _project(h,R,xi,clk,u,xe,ce):
    for j in range(8):u[j]=0.
    for l in range(2):
        for s in range(S):
            for j in range(8):
                u[j]+=R[0,l,s,j]*xi[l,s]
                if l==0 or h[6]<.5:u[j]+=R[1,l,s,j]*clk[l,s]
    for l in range(2):
        for s in range(S):
            a=xi[l,s];b=clk[l,s]
            for j in range(8):
                a-=R[0,l,s,j]*u[j]
                b-=R[1,l,s,j]*u[j]
            xe[l,s]=a;ce[l,s]=b

@njit
def _assemble(R,xe,ce,u,xi,clk):
    for l in range(2):
        for s in range(S):
            a=xe[l,s];b=ce[l,s]
            for j in range(8):
                a+=R[0,l,s,j]*u[j];b+=R[1,l,s,j]*u[j]
            xi[l,s]=a;clk[l,s]=b

@njit
def _tangent(x,h,xi,clk,m,eps,phase,next_phase,rho,sign,first,coef,R,Y,J):
    """Physical period and the derivative in the eight visible directions."""
    dt=eps/S
    q=np.empty(2);p=np.empty(2);g=np.empty(2);b=np.empty(2)
    dq=np.zeros((2,8));dp=np.zeros((2,8));df=np.empty((2,8))
    for l in range(2):
        q[l]=sqrt(2.)*x[2*l]*cos(x[2*l+1])
        p[l]=-sqrt(2.)*x[2*l]*sin(x[2*l+1])
        g[l]=exp(-2.*h[2+l]*dt);b[l]=sqrt(h[l]*(1.-g[l]*g[l]))
    Y[:]=0.;J[:,:]=0.
    for s in range(S):
        f=derivatives(q[0],q[1],m)
        step=sign*AMP*dt*(.5 if first and s==0 else 1.)
        for t in range(8):
            df[0,t]=f[2]*dq[0,t]+f[3]*dq[1,t]
            df[1,t]=f[3]*dq[0,t]+f[4]*dq[1,t]
        for l in range(2):
            z=coef[l,0,s];w=coef[l,1,s]
            Y[2*l]+=z*q[l];Y[2*l+1]+=w*q[l]
            speed=1. if l==0 else float(m)
            nu=sqrt(dt)*speed*h[5]
            a=2.*pi*speed/S+(h[4]*dt if l==1 else 0.)+nu*clk[l,s]
            c=cos(a);u=sin(a)
            pm=g[l]*(p[l]-step*f[l])+b[l]*xi[l,s]
            q[l],p[l]=c*q[l]+u*pm,c*pm-u*q[l]
            for t in range(8):
                J[2*l,t]+=z*dq[l,t];J[2*l+1,t]+=w*dq[l,t]
                v=g[l]*(dp[l,t]-step*df[l,t])+b[l]*R[0,l,s,t]
                ang=nu*R[1,l,s,t]
                old=dq[l,t]
                dq[l,t]=c*old+u*v+p[l]*ang
                dp[l,t]=c*v-u*old-q[l]*ang
    for l in range(2):
        j=2*l
        v=Y[j];w=Y[j+1]
        c=cos(phase[l]);u=sin(phase[l])
        Y[j]=c*v+u*w
        Y[j+1]=phase[l]+(c*w-u*v)/rho[l]
        r=Y[4+j]=sqrt(.5*(q[l]**2+p[l]**2))
        z=atan2(-p[l],q[l])-next_phase[l]
        Y[5+j]=next_phase[l]+atan2(sin(z),cos(z))
        for t in range(8):
            v=J[j,t];w=J[j+1,t]
            J[j,t]=c*v+u*w
            J[j+1,t]=(c*w-u*v)/rho[l]
            J[4+j,t]=(q[l]*dq[l,t]+p[l]*dp[l,t])/(2.*max(r,1.e-8))
            J[5+j,t]=(p[l]*dq[l,t]-q[l]*dp[l,t])/(2.*max(r*r,1.e-16))

@njit
def _start(x,mu,V,Q,A,d,last,L,step):
    a=np.empty(4);b=np.empty(8)
    for j in range(4):a[j]=mu[j]-x[j]
    flow._solve(V,a,b[:4])
    if not last:
        flow._solve(Q,d,b[4:])
        for j in range(4):
            for v in range(4):b[4+j]-=A[v,j]*b[v]
    else:b[4:]=0.
    for j in range(8):
        z=0.
        for v in range(j,8):z+=L[v,j]*b[v]
        step[j]=z

@njit
def _fit(Y,J,scale,obs,next_mu,V,last,step,precision,inflate):
    # Whiten rows of the local tangent and the adjusted response together.
    count=4 if last else 8
    C=np.empty((8,8));v=np.empty(8);u=np.empty(8)
    for j in range(count):
        a=(obs[j] if j<4 else next_mu[j-4])-Y[j]
        for t in range(8):a+=J[j,t]*step[t]
        if j<4:
            sd=scale[j]*inflate
        else:
            for l in range(4,j):
                w=V[j-4,l-4]
                a-=w*Y[l]
                for t in range(8):J[j,t]-=w*J[l,t]
            sd=V[j-4,j-4]
        Y[j]=a/sd
        for t in range(8):J[j,t]/=sd
    for j in range(8):
        a=0.
        for k in range(count):a+=J[k,j]*Y[k]
        v[j]=a
        for l in range(j+1):
            a=1. if j==l else 0.
            for k in range(count):a+=J[k,j]*J[k,l]
            C[j,l]=a
    _chol8(C,precision)
    _lower(precision,v,u)
    _upper(precision,u,step)

@njit
def _run(owner,slots,obs,r,phase,mom,resp,m,eps,logZ,mean,scale,mu,V,Q,A,d,xi,clk,
         x0,plant,signs,coef,iterations,inflate):
    n=len(owner);K=obs.shape[1]
    output=np.zeros(n);check=np.zeros(n)
    L=np.zeros((8,8));R=np.empty((2,2,S,8));P=np.zeros((8,8))
    x=np.empty(4);temp=np.empty(4);moved=np.empty(4)
    z=np.empty(8);step=np.empty(8);z1=np.empty(8)
    ex=np.empty((2,S));ec=np.empty((2,S));xx=np.empty((2,S));cc=np.empty((2,S))
    Y=np.empty(8);J=np.empty((8,8))
    for p in range(n):
        i=owner[p];h=slots[p]
        val=-logZ[p]
        for j in range(4):
            x[j]=x0[p,j]
            temp[j]=x[j]-mu[p,0,j]
            val+=log(V[p,0,j,j])
        val+=flow._half_norm(V[p,0],temp,moved)
        for k in range(K):
            last=k+1==K
            kk=k if last else k+1
            _basis(i,k,h,mom,resp,L,R)
            _project(h,R,xi[p,k],clk[p,k],z,ex,ec)
            _start(x,mu[p,k],V[p,k],Q[p,k],A[p,k],d[p,k],last,L,step)
            for it in range(iterations):
                _assemble(R,ex,ec,step,xx,cc)
                _tangent(x,h,xx,cc,m,eps,phase[i,k],phase[i,kk],r[i,k],
                         signs[p],k==0,coef,R,Y,J)
                _fit(Y,J,scale[p,k],obs[i,k],mu[p,kk],V[p,kk],last,step,P,inflate)
            if not plant:
                _upper(P,z,z1)
                for j in range(8):z[j]=step[j]+z1[j]
                _assemble(R,ex,ec,z,xi[p,k],clk[p,k])
            for j in range(8):
                v=0.
                for t in range(j,8):v+=P[t,j]*(z[t]-step[t])
                val+=.5*(v*v-z[j]*z[j])-log(P[j,j])
            for j in range(4):val-=log(scale[p,k,j])
            if not last:
                flow._coupled(x,h,xi[p,k],clk[p,k],m,eps,phase[i,k+1],moved,signs[p],k==0)
                for j in range(4):x[j]=moved[j]
            # Orthogonality diagnostic after either sampling or replay.
            _project(h,R,xi[p,k],clk[p,k],z1,xx,cc)
            for j in range(8):check[p]=max(check[p],abs(z[j]-z1[j]))
        output[p]=val
    return output,check

def run(state,owner,slots,sign,b,xi,clk,x0,plant,iterations=1,inflate=1.):
    if iterations<1 or inflate<=0.:raise ValueError('Invalid local linearization.')
    p=state['p']
    return _run(owner,slots,p['obs'],p['r'],p['phase'],state['G'][0],state['U'],
                state['m'],state['eps'],*b,xi,clk,x0,plant,sign,quadrature(state['m']),iterations,inflate)
