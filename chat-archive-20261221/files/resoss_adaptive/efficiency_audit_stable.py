"""Optional numerically stable equivalent of the conditional Legendre control.

Implements a different basis in the same control space, followed by row-weighted
QR. The original experiments do not call this function. For the high-precision
verification, mpmath is needed. Incidental auxiliary arrays are never persisted.
"""
from efficiency_audit_gate import A,load,save,np,eval_legendre,roots_legendre,softmax,objective

def bounded_nodes(h,k,order):
    # Keep mass within 70 log units of the constrained mode, scaling the
    # basis by a local width that also covers modes at either boundary.
    d=A*A*k
    center=np.clip(A*h/np.maximum(d,1.e-150),-1.,1.)
    slope=A*h-center*d
    scale=1./np.sqrt(1.+d+slope**2)
    span=140./np.maximum(np.sqrt(140.*d+slope*slope)+abs(slope),1.e-150)
    l=np.maximum(-1.,center-span)
    r=np.minimum(1.,center+span)
    x,w=roots_legendre(order)
    z=.5*((r-l)[:,None]*x+(r+l)[:,None])
    delta=z-center[:,None]
    wt=softmax(np.log(w)+delta*(slope[:,None]-.5*d[:,None]*delta),axis=1)
    return center,scale,z,wt

def basis(center,scale,t,count=6):
    x=(t-center[:,None])/scale[:,None]
    v=np.empty((*x.shape,count))
    v[...,0]=1.
    for j in range(1,count):
        v[...,j]=x*v[...,j-1]
    q=(1.-t*t)[...,None]*v
    p=(2.*t)[...,None]*v
    p[...,1:]-=q[...,:-1]*np.arange(1,count)/scale[:,None,None]
    return p,q

def stable(h,k,energy,t,score,degree=2,count=6,order=48,details=False):
    """Posterior training moments on [-1,1] for theta=A*t, given a raw theta score."""
    h,k,energy,t,score=map(lambda x:np.atleast_1d(np.asarray(x,float)),(h,k,energy,t,score))
    assert np.all(energy>=k) and np.all(k>=0.) and np.all(abs(t)<=1.)
    center,scale,x,wt=bounded_nodes(h,k,order)
    p,q=basis(center,scale,x,count)
    w=np.sqrt(wt)[...,None]
    g=A*(h[:,None]-A*k[:,None]*x)[...,None]*q-p
    v=np.concatenate((g*w,A*np.sqrt(energy-k)[:,None,None]*q*w),axis=1)
    norm=np.linalg.norm(v,axis=1,keepdims=True)
    v/=norm
    # Remove the intercept analytically before solving the direct least-squares
    # problem. A weighted QR avoids squaring a large condition number.
    j=np.arange(1,degree+1)
    leg=eval_legendre(j,x[...,None])
    target=(leg-np.sum(wt[...,None]*leg,axis=1,keepdims=True))*w
    u,r=np.linalg.qr(v,mode='reduced')
    rhs=u[:,:order].swapaxes(1,2)@target
    coef=np.linalg.solve(r,-rhs)
    pt,qt=basis(center,scale,t[:,None],count)
    tc=(A*score[:,None,None]*qt-pt)/norm
    out=eval_legendre(j,t[:,None])+(tc@coef)[:,0]
    if details:
        return out,np.linalg.cond(r)
    return out

def high_precision(h,k,e,t,score):
    import mpmath as mp
    with mp.workdps(100):
        a,h,k,e,t,score=map(lambda x:mp.mpf(float(x)),(A,h,k,e,t,score))
        c,d=a*h,a*a*k
        assert d>0.
        u=(d-abs(c))/mp.sqrt(2*d)
        v=(d+abs(c))/mp.sqrt(2*d)
        mass=mp.sqrt(mp.pi/(2*d))*mp.exp(c*c/(2*d))*(mp.erfc(-u)-mp.erfc(v))
        # For a mode outside the interval, evaluate erfc at positive arguments
        # directly rather than subtracting near-unit values of erf.
        f=[mass]
        for j in range(14):
            diff=mp.exp(c-d/2)-(-1)**j*mp.exp(-c-d/2)
            f.append((c*f[j]+(j*f[j-1] if j else 0)-diff)/d)
        f=[x/mass for x in f]
        poly=[[mp.mpf(1)],[mp.mpf(0),mp.mpf(1)]]
        for r in range(1,6):
            q=[mp.mpf(0)]+[(2*r+1)*z for z in poly[-1]]
            for i,b in enumerate(poly[-2]):
                q[i]-=r*b
            poly.append([z/(r+1)for z in q])
        P=poly[1:]
        Q=[[mp.mpf(0)]+[-z/(i+1)for i,z in enumerate(p)]for p in P]
        for q in Q:q[0]=-sum(q)
        Pd=[[i*z for i,z in enumerate(p) if i]for p in P]
        def bil(x,y):
            return sum(u*v*f[i+j]for i,u in enumerate(x) for j,v in enumerate(y))
        def val(coeff):
            return sum(u*t**i for i,u in enumerate(coeff))
        V=mp.matrix([[bil(x,y)+a*a*e*bil(q,w)for y,w in zip(P,Q)]for x,q in zip(P,Q)])
        D=mp.matrix([[bil(x,w)for w in Q] for x in Pd[:2]])
        corr=mp.matrix([a*score*val(q)-val(p)for p,q in zip(P,Q)])
        ans=mp.matrix([val(p)for p in P[:2]])+D*mp.lu_solve(V,corr)
        return np.array(list(map(float,ans)))

def run():
    rows=[];special=[]
    for m in (1,2,3):
        for u in range(24):
            d=load(m,u)
            h,k=d['dh'],d['dj']
            e=np.maximum(d['energy'],k)
            t=d['theta']/A
            score=d['force_clock']/d['jac']
            r,cond=stable(h,k,e,t,score,details=True)
            hi=stable(h,k,e,t,score,order=72)
            diff=np.max(abs(r-d['label_local'][:,:2]),axis=1)
            refine=abs(r-hi).max(axis=1)
            rows.append(dict(m=m,u=u,n=len(t),max_condition=cond.max(),max_difference=diff.max(),
                          rms_difference=np.mean(diff**2)**.5,above_1em8=int((diff>1.e-8).sum()),
                          above_1em5=int((diff>1.e-5).sum()),qr_refine=refine.max()))
            # Select the largest official-vs-QR label discrepancy in every replicate.
            i=int(np.argmax(diff))
            truth=high_precision(h[i],k[i],e[i],t[i],score[i])
            args=h[i:i+1],k[i:i+1],e[i:i+1]
            _,_,oldcond,_,_=objective(*args)
            special.append(dict(m=m,u=u,index=i,h=h[i],k=k[i],energy=e[i],t=t[i],score=score[i],
                  moment1=truth[0],moment2=truth[1],gram_condition=oldcond[0],qr_condition=cond[i],
                  official=max(abs(truth-d['label_local'][i,:2])),qr48=max(abs(truth-r[i])),qr72=max(abs(truth-hi[i]))))
        print(m,rows[-1],special[-1],flush=True)
    save('efficiency_audit_stable',rows)
    save('efficiency_audit_high_precision',special)
    print('max errors',*[max(x[k]for x in special)for k in ('official','qr48','qr72')])
    assert max(x['qr48']for x in special)<1.e-9
    assert max(x['qr_refine']for x in rows)<1.e-9

if __name__=='__main__':
    run()
