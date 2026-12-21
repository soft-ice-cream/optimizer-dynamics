"""Conditional-mean derivative at zero phase diffusion.

x_t = A_x exp(i(omega*t + u_t)) + noise
y_t = A_y exp(i(m*omega*t + w_t)) + noise
The path moments are q_x G, q_y G and q_xy G. Channel amplitudes and
measurement scales have the conjugate priors of rotorx_spectral.py.
"""
from rotorx_core import *
from functools import lru_cache
from scipy.interpolate import CubicSpline
from scipy.special import hyp2f1,gammaln
PRIMARY=('brown','jitter','bend','speed')
def unit_energy(z):
    scale=np.sqrt(np.sum(abs(z)**2,axis=1,keepdims=True))
    return z/np.where(scale>0.,scale,1.)
def basis(t,kind):
    """A real square root, G = B B^T. Time of history start is zero."""
    a=np.r_[I,t].astype(float)
    if kind=='brown':return (a[:,None]>=np.arange(1,t+1)).astype(float)
    if kind=='jitter':return np.eye(len(a))
    if kind=='bend':return (4*a*(t-a)/t**1.5)[:,None]
    if kind=='speed':return (a/np.sqrt(t))[:,None]
    if kind=='offset':return np.ones((len(a),1))
    raise KeyError(kind)
@lru_cache(None)
def kernel(t,kind):
    b=basis(t,kind)
    return b@b.T
def angular(r,h=.08,n=H):
    """Exact coefficient multiplying sum(z exp(-i phi)), with ||z||=1."""
    d=(n+h)*(n+h+1.-r)
    c=.5*np.sqrt(np.pi)*np.exp(gammaln(n+.5)-gammaln(n))
    return c*hyp2f1(.5,1.5-n,2.,r/d)/np.sqrt(d)
@lru_cache(None)
def table(h,n=H):
    r=np.linspace(0.,n,8193)
    return CubicSpline(r,angular(r,h,n))
@lru_cache(None)
def phases(N,t):
    return char(-2.*np.pi/N*(np.arange(N)[:,None]*np.r_[I,t]))
def dot(a,b):
    return np.einsum('ij,ij->i',a,b)
def raw_terms(v,n,h):
    p=v.sum(1)
    r=abs(p)**2
    den=n+h-r
    if np.any(den<h-1.e-7):raise ArithmeticError('Cauchy-Schwarz failure')
    slope=2.*(p[:,None].conj()*v).imag
    return p,r,den,slope
def project(v,n,raw,k):
    p,r,den,slope=raw
    p2=v@k.diagonal()
    kv=v@k
    direction=slope@k
    lap=2.*(dot(v.conj(),kv).real-(p.conj()*p2).real)
    norm=dot(direction,slope)
    J=n*n*norm/(den**2)
    ev=.5*n*lap/den+.5*(1.+1./n)*J
    return ev,J,direction*(n/den)[:,None],p2,lap,norm
def derivatives(vx,vy,grid,t,h,methods):
    """For each frequency, compute score traces and prediction derivatives."""
    rx=raw_terms(vx,H+1,h);ry=raw_terms(vy,H,h)
    zx,_,dx,ax=rx
    z,r,dy,ay=ry
    lookup=table(h)
    f=lookup(r);fp=lookup(r,1);fpp=lookup(r,2)
    output=dict(base=grid*z*f)
    tangent=1j*f[:,None]*(-vy)
    tangent[:,-1]+=1j*f*z
    tangent+=(z*fp)[:,None]*ay
    for name in methods:
        k=kernel(t,name)
        ex,jx,dex,*_=project(vx,H+1,rx,k)
        ey,jy,dey,p2,lap,norm=project(vy,H,ry,k)
        cross=H*dot(dex,ay)/dy
        lap_f=f*(-z*k[-1,-1]+2.*(vy@k[:,-1])-p2)
        lap_f+=2j*fp*(z*(ay@k[:,-1])-dot(vy,ay@k))
        lap_f+=z*(fpp*norm+fp*lap)
        for label,value in [('ex',ex),('ey',ey),('ec',cross),('jx',jx),('jy',jy),
                 ('ny',grid*(dot(tangent,dey)+.5*lap_f)),('nc',grid*dot(tangent,dex))]:
            output[name+'_'+label]=value
    return output
def sum_group(v,index,n):
    base=np.bincount(index,weights=v.real,minlength=n)
    return base+1j*np.bincount(index,weights=v.imag,minlength=n) if np.iscomplexobj(v) else base
def ordinary(hx,hy,w,l,yphase,i,n,h):
    """Two matched non-path tangents, changing the prior or temperature."""
    b=H+h
    r=abs(hy)**2
    v=hy*yphase
    a=table(h)(r)
    f=v*a
    center=f-sum_group(w*f,i,n)[i]
    p=-(H+1.)/(b+1.-abs(hx)**2)-H/(b-r)
    dh=-(2.*b+1.-r)/((b+1.)*b)*(.5*a+r*table(h)(r,1))
    return dict(temperature=sum_group(w*l*center,i,n),
                precision=sum_group(w*(p*center+v*dh),i,n))
def chunk(hist,current,m,t,N=4096,h=.08,limit=29.,methods=PRIMARY,batch=8192,prior=None):
    """Evaluate posterior sums after a uniform log-weight cutoff."""
    n=len(hist)
    x=unit_energy(np.column_stack([hist[:,:,0],current]))
    y=unit_energy(np.column_stack([hist[:,:,1],np.zeros(n,complex)]))
    grid=phases(N,t)
    idx=(np.arange(N)*m)%N
    hx=np.fft.fft(x[:,:H],n=N)+x[:,H,None]*grid[:,H]
    hy=np.fft.fft(y[:,:H],n=N)[:,idx]
    values=-float(H+1)*np.log(H+1+h-abs(hx)**2)-float(H)*np.log(H+h-abs(hy)**2)
    if prior is not None:
        loglike=values
        values=values+prior[0][prior[1]]
    values-=values.max(axis=1,keepdims=True)
    i,j=np.nonzero(values>=-limit)
    w=np.exp(values[i,j]);total=np.bincount(i,weights=w,minlength=n)
    weights=w/total[i]
    result=dict(active=np.bincount(i,minlength=n),missing=1.-total/np.exp(values).sum(axis=1))
    score=values[i,j]if prior is None else loglike[i,j]
    result.update(ordinary(hx[i,j],hy[i,j],weights,score,grid[idx[j],-1].conj(),i,n,h))
    if not methods:return result
    for piece in parts(len(w),batch):
        a,b=i[piece],j[piece]
        c=idx[b]
        vx=x[a]*grid[b]
        vy=y[a]*grid[c]
        spot=derivatives(vx,vy,grid[c,-1].conj(),t,h,methods)
        for key,value in spot.items():
            result[key]=result.get(key,0.)+sum_group(value*weights[piece],a,n)
        for name in methods:
            for k in ('x','y','c'):
                key=name+'_num'+k
                v=spot[name+'_e'+k]*spot['base']
                result[key]=result.get(key,0.)+sum_group(v*weights[piece],a,n)
    for name in methods:
        for k in ('x','y','c'):
            derivative=result.pop(name+'_num'+k)-result[name+'_e'+k]*result['base']
            if k!='x':derivative+=result.pop(name+'_n'+k)
            result[name+'_g'+k]=derivative
    return result
def evaluate(hist,current,m,horizon,prior=None,**opts):
    if m not in (2,3,4)or horizon not in HORIZONS:raise ValueError((m,horizon))
    if np.shape(hist)!=(len(hist),H,2)or np.shape(current)!=(len(hist),):raise ValueError
    hist=np.asarray(hist,dtype=complex);current=np.asarray(current,dtype=complex)
    def run(j):
        p=None if prior is None else(prior[0],prior[1][j])
        return chunk(hist[j],current[j],m,int(H-1+horizon),prior=p,**opts)
    out=mixed([run(j)for j in parts(len(hist),40)])
    if not all(np.isfinite(x).all()for x in out.values()):raise ArithmeticError('Non-finite response')
    return out
def combine(z,kind,m,c=1.,q=1.):
    return z[kind+'_gx']+q*m*m*z[kind+'_gy']+c*m*z[kind+'_gc']
def invariant(z,m):
    # Adding independent common constant velocity to a uniform frequency
    # leaves the continuum model unchanged, even for fixed observations.
    a=z['speed_ex']+m*m*z['speed_ey']+m*z['speed_ec']
    b=combine(z,'speed',m)
    return np.maximum(abs(a),abs(b))
def accurate(hist,current,m,horizon):
    z=evaluate(hist,current,m,horizon)
    check=invariant(z,m)
    refine=(check>1.e-5)|(z['missing']>5.e-10)
    if np.any(refine):
        a=evaluate(hist[refine],current[refine],m,horizon,N=8192,limit=35.)
        for k,v in a.items():z[k][refine]=v
    z['init_invariant']=check
    z['invariant']=invariant(z,m)
    z['refine']=refine
    if z['invariant'].max()>1.e-4:raise ArithmeticError('Grid did not converge')
    return z
def profile():
    from rotorx_api import harmonic
    rng=np.random.default_rng(2300820000)
    h=8
    for m in (2,3,4):
        d=data('rotor'+str(m))
        idx=rng.permutation(len(d['hist']))[:192]
        x=d['hist'][idx];r=d['ref'][idx,-1]
        start=time.perf_counter();z=evaluate(x,r,m,h)
        print('m',m,'s',time.perf_counter()-start,'active',z['active'].mean(),
              'omitted',z['missing'].max(),'base',abs(z['base']-harmonic(x,r,m,h,4096)).max(),flush=True)
        for key in PRIMARY:
            print(key,np.quantile(abs(combine(z,key,m)),[.1,.5,.9,1.]),flush=True)
if __name__=='__main__':profile()
