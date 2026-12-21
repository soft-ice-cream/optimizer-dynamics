"""Independent checks of the conditional linear projection via dense covariance and GH."""
from common import np,save,record
import period_core as pc
import period_global_second as gs
import period_global_second_check as dense
import period_fast_rb as rb
import period_fast_rb_plus as plus

def reference(d,y,m,tau):
    a,A,w=dense.posterior(d,m,y,0,tau)
    b,B,g=dense.posterior(d,m,y,1,tau)
    N=pc.S*len(y)
    step=np.ones(N);step[0]=.5
    f=m*w*step;g=g*step
    q,xi=a;z,eta=b
    grid,weight=np.polynomial.hermite_e.hermegauss(6)
    weight/=np.sqrt(2*np.pi)
    sd=np.sqrt(np.maximum(0.,np.diag(A[0][0])))
    xv=q[:,None]+sd[:,None]*grid
    slope=np.divide(np.diag(A[0][1]),sd,out=np.zeros_like(sd),where=sd>1.e-12)
    ev=xi[:,None]+slope[:,None]*grid
    n=m-1
    def Q(r):return (xv**r)@weight
    def J(r):return (ev*xv**r)@weight
    dz=f*J(n);de=g*Q(m)
    dx=g*m*Q(n)*eta
    if n>0:dx+=f*n*J(n-1)*z
    du=f*Q(n)*z
    score=dz@z+de@eta
    ED=(f**2*Q(2*n))@(z*z+np.diag(B[0][0]))+(g**2)@Q(2*m)
    def quadratic(C,u,v):
        return u@(C[0][0]@u)+2.*u@(C[0][1]@v)+v@(C[1][1]@v)
    VL=quadratic(A,dx,du)+quadratic(B,dz,de)
    # Explicitly integrate the latent thermal realization forward.
    u,v=d[7].transpose(1,0,2).reshape(2,N)
    q0,p0,F,gamma,det,nu=d[:6]
    h=tau/N
    clock=d[8].transpose(1,0,2).reshape(2,N)
    ang=(2*np.pi/pc.S*np.array([1,m])+h*det)[:,None]+np.sqrt(h)*nu[:,None]*clock
    c,s=np.cos(ang),np.sin(ang)
    damping=np.exp(-2*gamma*h)
    noise=np.sqrt(F*(-np.expm1(-4*gamma*h)))
    values=np.zeros((2,N));actual=d[7].transpose(1,0,2).reshape(2,N)
    for j in range(N):
        values[:,j]=q0
        p0=damping*p0+noise*actual[:,j]
        q0,p0=c[:,j]*q0+s[:,j]*p0,c[:,j]*p0-s[:,j]*q0
    q1,z1=values
    def raw(q,u,z,v):return (f*q**n*u)@z+(g*q**m)@v
    L=dx@(q1-q)+du@(u-xi)+dz@(z1-z)+de@(v-eta)
    H=raw(q1,u,z1,v);G=raw(2*q-q1,2*xi-u,2*z-z1,2*eta-v)
    base=score**2-ED+VL
    P=H-score-L;Qm=G-score+L
    orig=np.array([score,base+.5*(P**2+Qm**2),base,P,Qm,ED,VL,L,H,G])
    L1=dx@(q1-q)+du@(u-xi)
    def cond(a,b,t):
        p=f*a**n*b;v=g*a**m
        return p@z+v@eta-score-t,quadratic(B,p-dz,v-de)
    r0,v0=cond(q1,u,L1)
    r1,v1=cond(2*q-q1,2*xi-u,-L1)
    return orig,np.array([score,base+.5*(r0**2+r1**2+v0+v1),base,r0,r1,v0,v1,ED,VL])

def check():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(3,.51,'independent'),(12,.72,'mix'),
                                          (24,.72,'shared'),(48,.72,'independent'))):
            seed=1452200000+m*10000+j*100
            d=pc.draws(3,K,m,seed,tau,clock)
            d[6][0]=.018;d[6][1]=.16
            y,h,_=pc.physical(d,m,tau)
            out=rb.details(d,m,tau)
            variant=plus.details(d,m,tau)
            exact=gs.labels(d,m,tau)
            assert np.max(abs(exact[:,0]-out[:,0]))<1.e-8
            assert np.max(abs(h[:,0,0]-out[:,8]))<1.e-8
            assert np.min(exact[:,1]-out[:,2])>-1.e-8
            for i in range(3 if K<24 else 1):
                exp,other=reference(tuple(x[i] for x in d),y[i],m,tau)
                diff=abs(out[i]-exp)
                diff2=abs(variant[i]-other)
                err=dict(m=m,K=K,seed=seed,idx=i,clock=clock,tau=tau,
                        plus_abs=diff2.max(),plus_relative=np.max(diff2/(1.+abs(other))),
                        relative=np.max(diff/(1.+abs(exp))),**dict(zip(rb.DETAILS,diff)))
                rows.append(err)
                if max(err['relative'],err['plus_relative'])>1.e-7:raise ArithmeticError(err)
    save('period_global_fast_check',rows)
    print('maxima',{k:max(r[k] for r in rows) for k in (*rb.DETAILS,'relative','plus_abs','plus_relative')},flush=True)

def conditional_draws(base,m,y,seed,n):
    # Matheron's update of prior Gaussian draws to the fixed observed waveform.
    K=len(y);L=K*pc.S
    rng=np.random.default_rng(seed)
    d=[np.broadcast_to(x,(n,)+x.shape) for x in base]
    d[7]=rng.standard_normal((n,K,2,pc.S));d[9]=rng.standard_normal((n,K,2,2))
    for l in range(2):
        inp=[np.broadcast_to(x,(L+1,)+x.shape) for x in base]
        inp[7]=np.zeros_like(inp[7]);inp[9]=np.zeros_like(inp[9])
        inp[7][1:,:,l,:]=np.eye(L).reshape(L,K,pc.S)
        wave=pc.physical(tuple(inp),m,theta=0.)[0][:,:,l]
        v=np.stack([wave.real,wave.imag],-1).reshape(L+1,2*K)
        A=np.vstack((v[1:]-v[0],np.eye(2*K)*base[6][l]))
        z=np.stack((y[:,l].real,y[:,l].imag),1).ravel()-v[0]
        u=np.column_stack((d[7][:,:,l,:].reshape(n,L),d[9][:,:,l,:].reshape(n,2*K)))
        u+=(z-u@A)@np.linalg.solve(A.T@A,A.T)
        d[7][:,:,l,:]=u[:,:L].reshape(n,K,pc.S)
        d[9][:,:,l,:]=u[:,L:].reshape(n,K,2)
    return tuple(np.ascontiguousarray(x) for x in d)

def fixed():
    rows=[]
    for m in (1,2,3):
        K=12;seed=1452500000+10000*m
        d=pc.draws(3,K,m,seed)
        d[6][0]=.018;d[6][1]=.16
        y=pc.physical(d,m,theta=0.)[0]
        exact=gs.labels(d,m)
        for i in range(3):
            stores=[];plusrows=[];error=0.
            for k in range(8):
                sim=conditional_draws(tuple(x[i] for x in d),m,y[i],seed+100*i+10+k,512)
                error=max(error,np.max(abs(pc.physical(sim,m,theta=0.)[0]-y[i])))
                stores.append(rb.details(sim,m))
                plusrows.append(plus.labels(sim,m)[:,1])
            out=np.concatenate(stores)
            val=np.concatenate(plusrows)
            a,b,base,r,s,ED,VL,L,H,G=out.T
            res=b-exact[i,1]
            diff=np.max(abs(a-exact[i,0]))
            def t0(x):return np.mean(x)*np.sqrt(len(x))/np.std(x,ddof=1)
            row=dict(m=m,K=K,seed=seed,idx=i,n=len(out),wave_error=error,first_error=diff,
                 truth=exact[i,1],mean=b.mean(),se=res.std(ddof=1)/len(out)**.5,
                 plus_mean=val.mean(),plus_se=val.std(ddof=1)/len(out)**.5,
                 plus_z=t0(val-exact[i,1]),plus_var_ratio=val.var()/b.var(),
                 z=t0(res),L_z=t0(L),orth_z=t0(L*r),V_z=t0(L**2-VL),
                 var_ratio=b.var()/np.var(base+r**2))
            rows.append(row)
            if max(error,diff)>1.e-7:raise ArithmeticError(row)
            print(m,i,'fixed z',round(float(row['z']),3),'Y',error,flush=True)
    save('period_global_fast_fixed',rows)
if __name__=='__main__':check();fixed()
