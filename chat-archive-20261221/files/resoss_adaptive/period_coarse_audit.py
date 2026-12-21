"""Numerical checks for the period-level Stein and second-order corrections.
No files written. All seeds in [1470000000,1479999999].
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import argparse
from pathlib import Path
import hashlib
from time import perf_counter
import period_coarse as c
import period_coarse_shift as s
import period_coarse_second as sec

START=1471000000

def nearest(x,lo,dx,n):
    a=np.clip((x-lo)/dx,0.,n-1.)
    r=int(min(a,n-2))
    return r,a-r

def interpolate(t,x,lo,dx):
    r,v=nearest(x,lo,dx,len(t))
    return t[r]*(1.-v)+t[r+1]*v

def _local(u,clock,x,v,freq,loss,sig,g):
    # Rebuild the physical readout and covariance. No derivatives of lookups.
    table,corr=c._phase_table(freq)
    z=interpolate(interpolate(table,clock**2,0.,c.DM),x,-c.XMAX,c.DX)
    a,b,d=clock*v
    feats=np.array([x*x,a,b,d,a*a-clock*clock,b*b-clock*clock,d*d-clock*clock,
                    a*b,a*d,b*d,1.,x])
    base=(feats@z).reshape(2,2)@np.array([1.,1j])+loss*corr
    mu=u*base[0]+u.conjugate()*base[1]
    hh=interpolate(c._heat_table(freq),x,-c.XMAX,c.DX)
    Q,M,W=hh[:12].reshape(3,2,2)
    R=np.linalg.cholesky(sig**2*np.eye(2)+g*g*W)
    return mu,Q,M,R,hh[12:]


def _complex(x):
    return x[0]+1j*x[1]

def _real(z):
    return np.array([z.real,z.imag])


def check_tangent(m,K,seed,shared,n=3,dt=2.e-6):
    data=c.draws(n,K,m,seed,"shared" if shared else "independent")
    q,p,F,gamma,det,nu,sigma,z=data
    y,t=s.controls(data,m)
    eps=c.TAU/K;h=eps/c.S
    plus=z.copy();minus=z.copy()
    error=[]
    tr=np.zeros((n,2,2))
    for i in range(n):
        u=(q[i]-1j*p[i])/np.sqrt(2.)
        g=np.sqrt(.5*F[i]*(-np.expm1(-2*gamma[i]*eps)))
        clock=nu[i]*np.sqrt(eps)
        for k in range(K):
            rv=1j*2.**(-.5*(m+1))*np.array([m*u[0].conj()**(m-1)*u[1],u[0]**m])
            av=1j*nu[i]*u
            numer=(rv*av.conj()).real/(F[i]*gamma[i])
            denom=np.abs(av)**2/(F[i]*gamma[i])
            v=np.sqrt(eps)*numer/(1.+denom)
            if shared:v.fill(np.sqrt(eps)*numer.sum()/(1.+denom.sum()))
            for j,freq in enumerate((1,m)):
                raw=z[i,k,j]
                loss=gamma[i,j]*eps
                x=clock[j]*raw[0]+eps*det[i,j]
                mu,Q,M,R,_=_local(u[j],clock[j],x,raw[1:4],freq,loss,sigma[i,j],g[j])
                end=np.exp(-loss)*u[j]+g[j]*_complex(Q@raw[4:6])
                yc=mu+_complex(g[j]*M@raw[4:6]+R@raw[6:8])
                error.append(abs(yc-y[i,k,j]))
                for k0,(buf,delta) in enumerate([(plus,dt),(minus,-dt)]):
                    row=buf[i,k,j]
                    row[0]+=delta*v[j]
                    xm=clock[j]*row[0]+eps*det[i,j]
                    mm,Qm,Mm,Rm,_=_local(u[j],clock[j],xm,row[1:4],freq,loss,sigma[i,j],g[j])
                    src=(np.exp(1j*(x-xm))*end-np.exp(-loss)*u[j])/g[j]
                    row[4:6]=np.linalg.solve(Qm,_real(src))
                    row[6:8]=np.linalg.solve(Rm,_real(yc-mm)-g[j]*Mm@row[4:6])
                    if j==0 or not shared:
                        tr[i,k0,0]+=.5*(row[0]**2-raw[0]**2)
                        tr[i,k0,1]+=v[j]*row[0]
                    tr[i,k0,0]+=.5*np.sum(row[4:]**2-raw[4:]**2)
                    tr[i,k0,0]+=np.log(np.linalg.det(Qm@Rm)/np.linalg.det(Q@R))
                    w=-1j*nu[i,j]*v[j]*u[j]/np.sqrt(gamma[i,j]*F[i,j])
                    tr[i,k0,1]+=(w.conjugate()*_complex(row[4:6])).real
                u[j]=np.exp(1j*x)*end
    y1,L1,_=c.generate((*data[:-1],plus),m)
    y2,L2,_=c.generate((*data[:-1],minus),m)
    err=max(np.max(abs(y1-y)),np.max(abs(y2-y)),max(error))
    raw=np.column_stack([(tr[:,0,0]-tr[:,1,0])/(2*dt),
                         (L1[:,0]-L2[:,0])/(2*dt),
                         (tr[:,0,1]-tr[:,1,1])/(2*dt)])
    der=np.max(abs(raw-t[:,[2,4,5]]),axis=0)
    return np.r_[err,der]


def check_second(m,K,seed,n=16):
    # Compare each correction to a direct double sum on zero-offset rotations.
    data=c.draws(n,K,m,seed)
    q,p,F,gamma,det,nu,sig,z=data
    inc=sec.correction(data,m)
    eps=c.TAU/K;h=eps/c.S
    scale=-np.expm1(-4*gamma*h)
    coeff=2*h*h*np.exp(-2*gamma*h)/np.sqrt(F*scale)
    ref=np.zeros(n)
    phase=np.stack([c.PHASE,m*c.PHASE])
    kernel=np.tril(np.sin(phase[:,:,None]-phase[:,None,:]),-1)
    H=[]
    for freq in (1,m):
        U,_,_,L,_=c._heat_maps(freq,[0.])
        H.append(np.concatenate([U[0],L[0]],axis=0))
    for i in range(n):
        u=(q[i]-1j*p[i])/np.sqrt(2.)
        g=np.sqrt(.5*F[i]*(-np.expm1(-2*gamma[i]*eps)))
        for k in range(K):
            q0,q1=np.sqrt(2.)*(u[:,None]*np.exp(1j*phase)).real
            f=np.stack([m*q0**(m-1)*q1,q0**m])
            if k==0:f[:,0]*=.5
            a,b=np.einsum("jtr,jr->jt",kernel,f)
            diff=np.stack([m*q0**(m-1)*b,m*q0**(m-1)*a])
            if m>1:diff[0]+=m*(m-1)*q0**(m-2)*q1*a
            for j,freq in enumerate((1,m)):
                row=z[i,k,j]
                clock=nu[i,j]*np.sqrt(eps)
                x=clock*row[0]+eps*det[i,j]
                loss=gamma[i,j]*eps
                _,Q,_,R,_=_local(u[j],clock,x,row[1:4],freq,loss,sig[i,j],g[j])
                w=coeff[i,j]*(H[j]@diff[j])
                w[2:]=np.linalg.solve(R,g[j]*w[2:])
                ref[i]+=row[4:]@w
                u[j]=np.exp(1j*x)*(np.exp(-loss)*u[j]+g[j]*_complex(Q@row[4:6]))
    return np.max(abs(inc-ref))

def features(y,m):
    a,b=y[:,:,0],y[:,:,1]
    # Two bounded score-gradient multipliers at the zero predictor.
    x=(a[:,:-1].conj()**m*np.diff(b,axis=1)).imag.mean(1)
    z=(np.exp(-12.*abs(np.diff(b,axis=1))**2)).mean(1)
    return np.column_stack([np.tanh(4.*x),z])

def one_block(n,K,m,seed,clock):
    data=c.draws(n,K,m,seed,clock)
    y,t=s.controls(data,m)
    y0,L,_=c.generate(data,m)
    if np.max(abs(y-y0))>4.e-14 or np.max(abs(L-t[:,:2]))>1.e-9:
        raise ArithmeticError("shift changed the original surrogate")
    if t[:,7].min()<-1.e-10 or np.max(t[:,7]-t[:,6])>1.e-10:
        raise ArithmeticError("effective energy increased")
    d=sec.correction(data,m)
    A=t[:,:2].copy()
    A[:,1]+=d
    B=s.combine(t)
    B[:,1]+=d
    mult=features(y,m)
    raw=np.column_stack([A,A*mult])
    shifted=np.column_stack([B,B*mult])
    delta=shifted-raw
    return np.stack([raw.mean(0),shifted.mean(0),(raw**2).mean(0),(shifted**2).mean(0),
                     delta.mean(0),(delta**2).mean(0),
                     np.r_[t[:,6:].mean(0),np.mean(d*d),np.mean(L[:,1]**2)]])

def summarize(n,K,m,blocks,clock):
    seed=START+100000*m+K*1000
    stats=np.stack([one_block(n,K,m,seed+j,clock) for j in range(blocks)])
    def ratio(x):
        a,b,p,q,_,_,extra=x
        return np.r_[extra[1]/extra[0],(q-b*b)/(p-a*a),np.sqrt(extra[2]/extra[3])]
    averages=stats.mean(0)
    coeff=ratio(averages)
    leave=np.stack([ratio((stats.sum(0)-x)/(blocks-1)) for x in stats])
    se=leave.std(0)*np.sqrt(blocks-1)
    z=averages[4]*np.sqrt(blocks*n-1)/np.sqrt(averages[5]-averages[4]**2)
    print(m,K,clock,"eff, label1/2, grad1/2, extra ratio",np.round(coeff,5))
    print("            jackknife SE",np.round(se,5),"delta z",np.round(z,3),flush=True)

def timing(n,K,m,rep=7):
    rows=[]
    for j in range(rep+1):
        seed=START+800000+100*m+j
        steps=[lambda:c.batch(n,K,m,seed),
               lambda:s.batch(n,K,m,seed),
               lambda:sec.batch(n,K,m,seed,mode="resonant"),
               lambda:sec.batch(n,K,m,seed,mode="frozen"),
               lambda:sec.batch(n,K,m,seed,shift=True)]
        t=np.zeros(len(steps))
        for r in np.random.default_rng(seed).permutation(len(steps)):
            t0=perf_counter()
            steps[r]()
            t[r]=(perf_counter()-t0)*1.e6/n
        if j:rows.append(t)
    print("speed (us) base shift resonant2 frozen2 frozen2+shift",m,K,np.round(np.median(rows,0),3),flush=True)

def verify():
    for mod in (c,s,sec):
        print(Path(mod.__file__).name,hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest())
    all_err=[]
    for m in (1,2,3):
        seed=START+100*m
        for shared in (False,True):
            err=check_tangent(m,12,seed+int(shared),shared)
            all_err.append(err)
        inc=check_second(m,12,seed+5)
        print("m independent+shared max readout,T,dH,dT0,increment",m,np.max(all_err[-2:],axis=0),inc,flush=True)
        assert inc<1.e-10
    assert np.max(all_err)<1.e-5

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--n",type=int,default=512)
    arg.add_argument("--blocks",type=int,default=96)
    arg.add_argument("--clock",choices=("shared","independent","mix"),default="mix")
    arg.add_argument("--K",type=int,nargs="+",default=[12,24,48])
    arg.add_argument("--skip-speed",action="store_true")
    arg.add_argument("--verify-only",action="store_true")
    a=arg.parse_args()
    print(a)
    if a.n<1 or not 3<=a.blocks<1000 or min(a.K)<12 or max(a.K)>90:raise ValueError("invalid parameters")
    verify()
    if a.verify_only:return
    for m in (1,2,3):
        for K in a.K:
            if not a.skip_speed:timing(a.n,K,m)
            summarize(a.n,K,m,a.blocks,a.clock)

if __name__=="__main__":
    main()
