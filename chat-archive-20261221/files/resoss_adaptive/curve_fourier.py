"""Averaged endpoint correction: retain the even harmonics of the fast force.
Interpolate only the remaining response. Fitting is over angles, not over labels.
"""
from curve_teach_fit import *
from gate_curve import _integrate

def harmonics(x,m):
    s=2.*np.asarray(x)[:,None]*np.arange(1,m+1)
    return np.column_stack([np.ones(len(x)),np.cos(s),np.sin(s)])

def matrix(z,k,kind='12'):
    j,a=weights_interp(k,kind)
    w=np.zeros((len(j),k))
    np.add.at(w,(np.arange(len(j))[:,None],j),a)
    return w

def fourier_weights(d,k,kind):
    u=categories(d)[0];z=u[80:241:160//(k-1)]
    assert k==len(z)
    L=matrix(z,k)
    m=d.m if kind!='foreign'else 2 if d.m==3 else 3
    B=harmonics(z,m);T=harmonics(u,m)
    if kind in ('linear','linear2'):
        B=np.column_stack([B,z[:,None]*B]);T=np.column_stack([T,u[:,None]*T])
    if kind=='poly2':
        B=harmonics(z,2*m);T=harmonics(u,2*m)
    if kind in ('harmonic','linear','linear2','foreign','poly2'):
        # Center the oscillatory features and preserve constants under truncation.
        C=B[:,1:]-B[:,1:].mean(0)
        D=T[:,1:]-B[:,1:].mean(0)
        Q=np.linalg.pinv(C,rcond=1.e-6)
        R=(D-L@C)@Q
        if kind=='linear2':
            # An explicit cap on amplification of an arbitrary residual.
            R=R/np.maximum(1.,np.sum(abs(R),1,keepdims=True)/1.5)
        a=L+R
    elif kind=='spline':a=matrix(z,k,'spline')
    elif kind=='plain':a=L
    else:raise KeyError(kind)
    assert np.max(abs(a.sum(1)-1.))<1.e-6
    return a

@lru_cache(maxsize=1024)
def fourier_fit(d,k,kind):
    if kind=='plain':return weights_interp(k,'12')
    if k>21:raise ValueError('Limit dense interpolation to inexpensive tiers')
    A=fourier_weights(d,k,kind)
    return np.tile(np.arange(k,dtype=np.int64),(len(A),1)),np.ascontiguousarray(A)

def fourier_log(F,d,Y,kind):
    if F.shape[1]>21:return high(F,d,Y)
    u,p=categories(d)
    j,a=fourier_fit(d,F.shape[1],kind)
    v=_integrate(np.ascontiguousarray(F),j,a,phase_rotation(u,d,False),p,Y,MULT,CUBIC)
    if not np.isfinite(v).all():raise ArithmeticError('integrate')
    return v

def two_scale():
    rows=[]
    for m in [1,2,3]:
        for K in (4,8,16,32,64,128,256,512):
            d=Spec(m=m,K=K,tau=.72,nu=.7,heat=.9)
            p=categories(d)[0]
            z=np.array([[.92+.14j,-.35+.71j]])
            t=np.array([[.12,-.09]])
            F=encode_many(z,t,d,p)[0]
            for n in [11,21]:
                b=F[80:241:160//(n-1)]
                for name in ['plain','harmonic','foreign','linear2']:
                    W=fourier_weights(d,n,name)
                    err=np.linalg.norm(F-W@b,axis=1)
                    H=harmonics(p,m)
                    a=dict(m=m,K=K,n=n,name=name,max=err.max(),core=err[80:241].max(),
                       mean=err@np.exp(categories(d)[1]),
                       condition=np.max(np.sum(abs(W),axis=1)),reproduction=abs(W@H[80:241:160//(n-1)]-H).max())
                    rows.append(a)
    save('curve_fourier_limit',rows)
    for a in rows:
        if a['m']==3 and a['n']==11 and a['name']!='linear2':
            print(a['K'],a['name'],*[round(a[k],12)for k in ('core','mean','condition','reproduction')],flush=True)

def hold_training(k,r):
    a=bundle(k,r);d=DESIGN[k]
    z=unstack(a['X'][:,12:16]);t=a['X'][:,16:18]
    y=load(testpath(k,r))['Y'][:BATCH]
    return z,t,y,a,d

def pilot():
    rows=[]
    for k in TRAIN_KEYS:
        z,t,y,a,d=hold_training(k,4)
        p=categories(d)[0];u=p[80:241:8]
        F=encode_many(z,t,d,u)
        w=physics_prior(a['X'])
        peak=a['C'][:,8]
        for n,f in [(11,F[:,::2]),(21,F)]:
            for name in ['plain','harmonic','foreign','linear2','spline']:
                W=fourier_weights(d,n,name)
                v=fourier_log(f,d,y,name)
                g=guarded(physics_log(v,w)[:,None],y)[:,0]-a['ref']
                if name=='plain':assert abs(g-a['error'][:,int(n==21)]).max()<1.e-8
                x=abs(g)
                rows.append(dict(k=k,n=n,name=name,mean=x.mean(),normal=x[peak<3.].mean(),
                     below=x[peak<4.].mean(),max=x.max(),median=np.median(x),
                     condition=np.max(np.sum(abs(W),axis=1))))
        print(k,'ready',flush=True)
    save('curve_fourier_pilot',rows)
if __name__=='__main__':
    if sys.argv[1]=='limit':two_scale()
    else:pilot()
