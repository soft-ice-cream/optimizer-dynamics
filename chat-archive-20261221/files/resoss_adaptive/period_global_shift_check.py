"""Independent full covariance clock derivative checks, including real finite differences."""
from common import np,record,save,time
import period_core as pc
import period_global_shift as gs
import period_global_check as ref

def analytic_dense(data,y,vel,m,tau):
    """Differentiate all unit impulse responses before forming one dense Gaussian."""
    q0,p0,F,gamma,offset,speed,sigma,_,clk,_=data
    K=len(y);N=pc.S*K;h=tau/N
    deriv=np.zeros(2)
    for l in range(2):
        freq=(1,m)[l]
        a=np.exp(-2.*gamma[l]*h)
        b=np.sqrt(F[l]*(-np.expm1(-4*gamma[l]*h)))
        angles=2*np.pi*freq/pc.S+h*offset[l]+np.sqrt(h)*speed[l]*clk[:,l].ravel()
        dtheta=np.sqrt(h)*speed[l]*vel[:,l].ravel()
        # x=q-i p. Each coefficient is [value, first, second derivative].
        Q=np.zeros((3,N+1),complex);Q[0,0]=q0[l]-1j*p0[l]
        A=np.zeros((3,K,N+1),complex)
        wave=np.sqrt(2.)/pc.P*np.exp(-2j*np.pi*freq*np.arange(pc.P)/pc.P)
        for j in range(N):
            if j%2==0:A[:,j//pc.S]+=wave[(j%pc.S)//2]*Q.real
            Q.imag*=a
            Q[0,j+1]=-1j*b
            Q*=np.exp(1j*angles[j])
            z=1j*dtheta[j]
            Q[2]+=z*(2.*Q[1]+z*Q[0]);Q[1]+=z*Q[0]
        H=np.stack([A.real,A.imag],axis=2).reshape(3,2*K,N+1)
        delta=-H[:,:,0].copy()
        delta[0]+=np.stack([y[:,l].real,y[:,l].imag],1).ravel()
        v0,v1,v2=delta
        B0,B1,B2=H[:,:,1:]
        V=B0@B0.T+sigma[l]**2*np.eye(2*K)
        d=B1@B0.T;d=d+d.T
        e=B2@B0.T;e=e+e.T+2*B1@B1.T
        P=np.linalg.inv(V)
        P1=-P@d@P
        P2=-2.*P1@d@P-P@e@P
        deriv[0]-=.5*(np.trace(P@d)+2*v1@(P@v0)+v0@(P1@v0))
        deriv[1]-=.5*(np.trace(P@e+P1@d)+2*v2@(P@v0)+2*v1@(P@v1)
                        +4*v1@(P1@v0)+v0@(P2@v0))
    return deriv

def logp(d,y,m,tau):
    # Independent sensor-level Gaussian via deterministic and individual
    # impulse responses of the original physical simulator at zero coupling.
    K=len(y)
    n0=2*K*pc.S
    u=[np.broadcast_to(a,(n0+1,)+a.shape) for a in d]
    u[7]=np.zeros_like(u[7]);u[9]=np.zeros_like(u[9])
    u[7].reshape(n0+1,n0)[1:].flat[::n0+1]=1.
    Y=pc.physical(tuple(u),m,tau,theta=0.)[0]
    V=np.stack((Y.real,Y.imag),-1).reshape(n0+1,-1)
    z=np.stack((y.real,y.imag),-1).ravel()
    sd=np.tile(np.repeat(d[6],2),K)
    A=V[1:]-V[0]
    S=A.T@A+np.diag(sd**2)
    res=z-V[0]
    return -.5*(res@np.linalg.solve(S,res)+np.linalg.slogdet(S)[1])

def fd(data,y,vel,m,tau):
    K=len(y);scale=data[5]*np.sqrt(tau/(K*pc.S))
    clock=np.cumsum(vel.transpose(1,0,2).reshape(2,-1),axis=1)*scale[:,None]
    h=.026/max(1.,np.max(abs(clock)))
    def values(step):
        d=(*data[:8],data[8]+step*vel,data[9])
        return logp(d,y,m,tau),ref.dense(d,m,y,tau)
    # Sixth-order real finite differences, evaluated at fixed Y.
    w=np.array([values(h*j) for j in range(-3,4)])
    w-=w[3].copy()
    a,b=(np.array([-1.,9.,-45.,0.,45.,-9.,1.])@w)/(60*h)
    c=(np.array([2.,-27.,270.,-490.,270.,-27.,2.])@w[:,0])/(180*h*h)
    return np.array([a,c,b]),h

def verify():
    rows=[]
    for m in (1,2,3):
        for j,(K,clock,tau) in enumerate([(1,'shared',.72),(3,'independent',.28),(12,'shared',.72),
                                          (12,'independent',.72),(48,'mix',.72)]):
            seed=1451300000+10000*m+j*100
            d=pc.draws(3,K,m,seed,tau,clock)
            d[6][0]=.018;d[6][1]=.16
            y=pc.physical(d,m,tau,theta=0.)[0]
            y[1,0,0]+=.015-.03j
            y[1,-1,1]-=.012j
            g=np.random.default_rng(seed+1)
            v=g.standard_normal(d[8].shape)
            shared=np.all(d[8][:,:,0]==d[8][:,:,1],axis=(1,2))
            v[shared,:,1]=v[shared,:,0]
            clean=(*d[:7],None,d[8],None)
            out=gs.directional(clean,m,y,v,tau)
            a=gs.directional(d,m,y,-2.*v,tau)
            hom=np.max(abs(a-out*np.array([-2.,4.,-2.]))/(1.+abs(a)))
            zero=gs.directional(d,m,y,np.zeros_like(v),tau)
            assert np.max(abs(zero))==0. and hom<1.e-10
            for i in range(3):
                data=tuple(x[i] for x in d)
                ana=analytic_dense(data,y[i],v[i],m,tau)
                diff=abs(out[i,:2]-ana)
                row=dict(m=m,K=K,tau=tau,clock=clock,seed=seed,idx=i,homogeneity=hom,
                        log1=out[i,0],log2=out[i,1],H1=out[i,2],abs1=diff[0],abs2=diff[1],
                        relative=np.max(diff/(1.+abs(ana))),step='',fd1='',fd2='',fdH='',relfd='')
                if K<=12:
                    val,h=fd(data,y[i],v[i],m,tau)
                    err=abs(out[i]-val)
                    row.update(step=h,fd1=err[0],fd2=err[1],fdH=err[2],
                               relfd=np.max(err/(1.+abs(out[i]))))
                    if row['relfd']>2.e-5:raise ArithmeticError(row)
                if row['relative']>1.e-7:raise ArithmeticError(row)
                rows.append(row)
            print(m,K,clock,'dense max',max(r['relative'] for r in rows),
                  'fd max',max(r['relfd'] for r in rows if r['relfd']!=''),flush=True)
        save('period_global_shift_check',rows)
    maxima={k:max(r[k] for r in rows if r[k]!='')
           for k in ('homogeneity','abs1','abs2','relative','fd1','fd2','fdH','relfd')}
    bench=[]
    for m in (1,2,3):
        for K in (12,24,48):
            seed=1451500000+m*10000+K
            d=pc.draws(256,K,m,seed)
            y=pc.physical(d,m,theta=0.)[0]
            # Speed only. Use the given shared/independent clock pattern.
            dt=[]
            for i in range(5):
                t=time.perf_counter()
                gs.directional(d,m,y,d[8])
                dt.append((time.perf_counter()-t)*1.e3/len(y))
            bench.append(dict(m=m,K=K,seed=seed,n=256,ms_per_record=np.median(dt)))
    print(maxima,bench,flush=True)
    record('period_global_shift_summary',dict(maxima=maxima,bench=bench))

if __name__=='__main__':verify()
