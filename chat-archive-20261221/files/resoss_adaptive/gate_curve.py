"""Approximate the response field, never the posterior weights or the data.

A compact representation keeps every interpolated conditional component
normalized. It can be tabulated in the physical or the co-rotating frame.
"""
from gate_adaptive import *
from itertools import combinations_with_replacement
from scipy.special import roots_hermitenorm
LOW=np.column_stack(np.tril_indices(4)).astype(np.int64)
CUBIC=np.array(list(combinations_with_replacement(range(4),3)),np.int64)
MULT=np.array([1 if i==k else (3 if i==j or j==k else 6)for i,j,k in CUBIC],float)
ND=38
def pack(E,V,B,T):
    W,u,l=geometry(V,B)
    K=tens(W,T)
    for i in range(4):W[:,i,i]=np.log(W[:,i,i])
    f=np.column_stack((E,u,W[:,LOW[:,0],LOW[:,1]],K[:,CUBIC[:,0],CUBIC[:,1],CUBIC[:,2]]))
    assert f.shape==(len(E),ND)and np.isfinite(f).all()
    return f
def encode(z,t,d,phase,lab=False,check=False):
    E,V,B=base_state(z,t,d,phase)
    H,T=micro(z,t,d,phase)
    if check and abs(H-V).max()>1.e-5:raise ArithmeticError('covariance mismatch')
    if not lab:return pack(E,V,B,T)
    R=np.zeros_like(V)
    for i,m in enumerate((1,d.m)):
        c=np.cos(m*phase);s=np.sin(m*phase)
        p=2*i
        R[:,p,p]=c;R[:,p+1,p+1]=c
        R[:,p+1,p]=s;R[:,p,p+1]=-s
    return pack(mv(R,E),R@V@R.transpose(0,2,1),mv(R,B),tens(R,T))
def encode_many(z,t,d,angles,lab=False,chunk=8192,check=False):
    m=len(angles);n=len(z)
    size=max(1,chunk//m);F=np.empty((n,m,ND))
    for j in range(0,n,size):
        A=np.repeat(z[j:j+size],m,0);B=np.repeat(t[j:j+size],m,0)
        r=len(A)//m
        F[j:j+size]=encode(A,B,d,np.tile(angles,r),lab,check).reshape(r,m,ND)
    return F
def indices(p,u):
    # Four consecutive nodes, one-sided at the ends. Clamp the vector of
    # parameters outside the tabulated interval, while retaining the carrier.
    n=len(p);k=min(4,n)
    x=np.clip(u,p[0],p[-1])
    start=np.clip(np.searchsorted(p,x,side='right')-2,0,n-k)
    j=start[:,None]+np.arange(k)[None,:]
    a=np.ones_like(j,dtype=float)
    for b in range(k):
        for c in range(k):
            if b!=c:a[:,b]*=(x-p[j[:,c]])/(p[j[:,b]]-p[j[:,c]])
    if abs(a.sum(1)-1.).max()>1.e-10:raise ArithmeticError('weights')
    return j,a

def phase_rotation(y,d,lab):
    if lab:y=np.zeros_like(y)
    return np.column_stack((np.cos(y),np.sin(y),np.cos(d.m*y),np.sin(d.m*y)))

@njit
def _integrate(fields,idx,alpha,rot,lp,Y,multi,unique):
    n,m=Y.shape[0],len(lp)
    ans=np.full((n,8),-np.inf)
    w=np.empty(38);r=np.empty(4);b=np.empty(4);x=np.empty(4);s=np.empty(8)
    for i in range(n):
        for j in range(m):
            # Interpolated unconstrained real parameters, positive inverse
            # Cholesky diagonal by exponentiation.
            for l in range(38):
                z=0.
                for q in range(idx.shape[1]):z+=fields[i,idx[j,q],l]*alpha[j,q]
                w[l]=z
            for l in range(0,4,2):
                b[l]=rot[j,l]*Y[i,l]+rot[j,l+1]*Y[i,l+1]-w[l]
                b[l+1]=rot[j,l]*Y[i,l+1]-rot[j,l+1]*Y[i,l]-w[l+1]
            z=lp[j]-2.*log(2.*pi)
            k=8;q0=0.;q1=0.;u2=0.;ur=0.
            for l in range(4):
                a=0.
                for a0 in range(l):
                    a+=w[k]*b[a0]
                    k+=1
                z+=w[k]
                x[l]=a+exp(w[k])*b[l]
                k+=1
                u=w[4+l]
                r[l]=x[l]-u
                q0+=x[l]*x[l]
                q1+=r[l]*r[l]
                u2+=u*u
                ur+=u*r[l]
            H=0.;L=0.;v=0.
            for l in range(20):
                p=unique[l,0];q=unique[l,1];o=unique[l,2]
                c=w[l+18]
                H+=multi[l]*c*r[p]*r[q]*r[o]
                if p==q:L+=c*r[o]
                elif q==o:L+=c*r[p]
                v+=multi[l]*c*c
            H/=6.;L*=-.5;v/=6.
            h=H+L
            s[0]=-.5*q0
            s[1]=-.5*q1
            s[2]=s[1]+log(1.+np.tanh(np.tanh(h)))
            s[3]=s[1]+log(1.+h+.5*h*h)-np.log1p(.5*v)
            s[4]=-.5*q1/.78-2.*log(.78)+log(1.+np.tanh(np.tanh((H/.78+L)/sqrt(.78))))
            s[5]=-.125*q0-2.*log(4.)
            s[6]=log(1.5)-4.*np.log1p(.25*q0)
            s[7]=-.5*(q1-ur*ur/(1.+u2)+np.log1p(u2))
            for l in range(8):
                a=z+s[l];q=ans[i,l]
                if q<a:q,a=a,q
                ans[i,l]=q+np.log1p(exp(a-q))
    return ans
def integrate(F,p,d,Y,mode='interp',lab=False):
    if mode=='interp':
        u,lp=categories(d)
        idx,a=indices(p,u)
    else:
        if mode=='exact':u,lp=categories(d,len(p)-1)
        elif mode=='hermite':
            u,g=hermite(d,len(p))
            lp=np.log(g)
        else:raise KeyError(mode)
        if not np.allclose(p,u,atol=1.e-12,rtol=1.e-12):raise ValueError('phase knots')
        idx=np.arange(len(p))[:,None];a=np.ones_like(idx,dtype=float)
    r=phase_rotation(u,d,lab)
    v=_integrate(np.ascontiguousarray(F),idx,a,r,lp,Y,MULT,CUBIC)
    if not np.isfinite(v).all():raise ArithmeticError('scores')
    return v
def knots(d,m,span=5.):
    if m==1 or d.nu==0.:return np.zeros(1)
    return np.linspace(-span,span,m)*clock_std(d)
def hermite(d,m):
    if d.nu==0.:return np.zeros(1),np.ones(1)
    x,w=roots_hermitenorm(m)
    return x*clock_std(d),w/w.sum()
def query(z,t,d,Y,m=17,span=5.,lab=False,mode='interp'):
    if mode=='interp':p=knots(d,m,span)
    elif mode=='hermite':p=hermite(d,m)[0]
    elif mode=='exact':p=categories(d,m-1)[0]
    else:raise ValueError('Unknown mode')
    F=encode_many(z,t,d,p,lab)
    return integrate(F,p,d,Y,mode,lab)
def test():
    rows=[]
    for j,k in enumerate(('I','K','N','O','R','U','V')):
        d=DESIGN[k];seed0=4090000000+10000*j
        a=holdout(d,seed0,20)
        z,t,y=a['z'],a['t'],a['end'][:,0]
        q=forecast(z,t,d,y,twice=False)
        p=categories(d)[0]
        v=encode_many(z,t,d,p,False,check=True)
        w=encode_many(z,t,d,p,True,check=True)
        x=integrate(v,p,d,y,'exact')
        u=integrate(w,p,d,y,'exact',True)
        a0=abs(q['local']-x).max()
        b=abs(q['local']-u).max()
        c=abs(integrate(v,p,d,y)-x).max()
        assert max(a0,b,c)<1.e-6,(a0,b,c)
        X=q['X']
        ll=lambda g:guarded(physics_log(g,physics_prior(X))[:,None],y)[:,0]
        baseline=ll(x)
        row=dict(group=k,coframe=a0,lab=b,interp=c)
        for m in (1,5,9,17,33,65):
            h=query(z,t,d,y,m)
            row['err'+str(m)]=np.mean(abs(ll(h)-baseline))
        print(row,flush=True);rows.append(row)
    save('gatecurve_check',rows)
if __name__=='__main__':test()
