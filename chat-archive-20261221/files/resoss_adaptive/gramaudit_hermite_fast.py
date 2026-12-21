"""Two-pass scalar loops for an equal-kernel timing comparison."""
from common import np
from period_core import njit
from math import exp,expm1


@njit
def hermite4(e,t,p,mu,m,b,A):
    n,h=e.shape[:2]
    out=np.zeros((n,2))
    W=A*b
    base=.5*W*W*(1.-mu*mu)
    for a in range(n):
        q0=p[a,0]
        q1=p[a,1]
        v0=t[a,0]-mu
        v1=t[a,1]-mu
        u=q0*v0
        g=q1*v1
        d2=u*v0+g*v1-m[2]
        d3=u*v0*v0+g*v1*v1-m[3]
        d4=u*v0**3+g*v1**3-m[4]
        d5=u*v0**4+g*v1**4-m[5]
        for j in range(2):
            v=t[a,j]
            shift=W*(t[a,1-j]-v)
            c=W*(mu-v)
            top=peak=-1.e300
            for k in range(h):
                ll=e[a,k,0]
                z=e[a,k,1]
                i=e[a,k,2]
                peak=max(peak,ll,ll+shift*(z-.5*shift*i))
                top=max(top,ll+c*(z-.5*c*i)-base*i)
            num=den=ref=0.
            s0=s1=s2=s3=s4=0.
            for k in range(h):
                ll=e[a,k,0]
                z=e[a,k,1]
                i=e[a,k,2]
                change=shift*(z-.5*shift*i)
                w0=exp(ll-peak)
                w1=exp(ll+change-peak)
                den+=p[a,j]*w0+p[a,1-j]*w1
                if change>=0.:
                    num+=w1*expm1(-change)
                else:
                    num-=w0*expm1(change)
                d=base*i
                r=exp(ll+c*(z-.5*c*i)-d-top)
                ref+=r
                y=z-c*i
                t2=.5*(y*y-i)
                t3=(y*t2-i*y)/3.
                t4=(y*t3-i*t2)/4.
                s0+=r*(1.+d+.5*d*d)
                s1+=r*(1.+d)*y
                s2+=r*(1.+d)*t2
                s3+=r*t3
                s4+=r*t4
            D=s0+W*W*(s2*m[2]+W*(s3*m[3]+W*s4*m[4]))
            N=A*(s1*m[2]+W*(s2*m[3]+W*(s3*m[4]+W*s4*m[5])))
            DD=W*W*(s2*d2+W*(s3*d3+W*s4*d4))
            DN=A*(s1*d2+W*(s2*d3+W*(s3*d4+W*s4*d5)))
            slope=N/max(ref,D)
            out[a,j]=(num*p[a,j]*(v-mu)/b+exp(top-peak)*(DD*slope-DN))/den
    return out


@njit
def standard(e,t,x,w,mu,b,A):
    """Centered positive charts containing each supplied branch anchor."""
    n,h=e.shape[:2]
    out=np.empty(t.shape)
    W=A*b
    for a in range(n):
        for j in range(t.shape[1]):
            peak=-1.e300
            for k in range(h):
                ll=e[a,k,0]
                z=e[a,k,1]
                i=e[a,k,2]
                for r in range(x.shape[1]):
                    move=W*(x[a,r]-t[a,j])
                    peak=max(peak,ll+move*(z-.5*i*move))
            den=num=0.
            for k in range(h):
                ll=e[a,k,0]
                z=e[a,k,1]
                i=e[a,k,2]
                u=exp(ll-peak)
                for r in range(x.shape[1]):
                    move=W*(x[a,r]-t[a,j])
                    change=move*(z-.5*i*move)
                    v=exp(ll+change-peak)
                    den+=v*w[a,r]
                    if change>=0.:
                        dv=-v*expm1(-change)
                    else:
                        dv=u*expm1(change)
                    num+=dv*w[a,r]*(x[a,r]-mu)
            out[a,j]=num/(b*den)
    return out
