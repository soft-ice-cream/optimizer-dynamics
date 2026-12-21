"""Pointwise Stein equations and exact cubature at finite physical coupling."""
from period_flow import *
import period_flow_kernel as pf
import period_global_check as gc
def linear(n,K,t,seed,clock):
    # Independent Gaussian law at the actual parameter. A's columns perturb
    # thermal and measurement noises, computed with the physical simulator.
    m=1
    src=draws(1,K,m,seed,clock=clock)
    y=physical(src,m,theta=t)[0]
    di=direction(smooth(src,y),src,m)
    a=clock_stats(src,di)[0][0]
    d1=src[7].size
    d=d1+src[9].size
    def inputs(points):
        data=[np.repeat(v,len(points),axis=0)for v in src]
        data[7]=points[:,:d1].copy().reshape(data[7].shape)
        data[9]=points[:,d1:].copy().reshape(data[9].shape)
        return data
    def real(v):return np.stack([v.real,v.imag],axis=-1).reshape(len(v),-1)
    grid=np.vstack([np.zeros((1,d)),np.eye(d)])
    z=real(physical(inputs(grid),m,theta=t)[0])
    A=(z[1:]-z[:1]).T
    B=A.T@np.linalg.inv(A@A.T)
    mu=B@(real(y)[0]-z[0])
    P=np.eye(d)-B@A
    cub=mu[None,:]+np.sqrt(d)*np.vstack([P,-P])
    repeated=inputs(cub)
    obs,score=labels(repeated,1,t)
    import period_flow_physical as direct_force
    obs2,physical_labels=direct_force.labels(repeated,1,t)
    assert np.max(abs(obs-obs2))<1.e-9
    score.update(physical_labels)
    err=np.max(abs(obs-y))
    def likelihood(step,translate):
        sample=[r[0]for r in src]
        if translate:sample[8]=sample[8]-di[0]*step
        return gc.linear_logp(tuple(sample),y[0],t+step,TAU)+(a*step if translate else 0.)
    h=.0002
    def deriv(flag):
        return sum(coef*likelihood(i*h,flag) for i,coef in ((-2,1),(-1,-8),(1,8),(2,-1)))/(12*h)
    direct=deriv(False);shift=deriv(True)
    dif={k:abs(np.mean(score[k])-v) for k,v in [('path',direct),('heat',direct),('clock',shift),('flow',shift),
                                               ('force',direct),('force_clock',shift)]}
    return dict(K=K,seed=seed,theta=t,clock_type=clock,obs=err,direct=direct,translated=shift,**dif)
def pointwise(K,m,seed):
    n=6
    data=draws(n,K,m,seed)
    t=np.array([-.6,-.1,0.,.25,.45,.8])
    y=physical(data,m,theta=t)[0]
    direction_c=direction(smooth(data,y),data,m)
    f=pf.fields(data,m,t,direction_c)
    vals,A,B,P,T=components(data,m,t,f)
    H,D,H0,D0,phi,_=vals.T
    # Independent evaluation of the polynomial tilt and its total derivative.
    h=TAU/(S*K)
    g=np.exp(-2*data[3]*h)
    w=-h*g/np.sqrt(data[2]*(1.-g*g))
    def forces(x):
        r=np.stack([m*x[:,:,0]**(m-1)*x[:,:,1],x[:,:,0]**m],axis=2)*w[:,None,:,None]
        r[:,0,:,0]*=.5
        return r
    def dot(x,y):return (x*y).sum((1,2,3))
    d=forces(f.q)
    heat=dot(d,data[7])
    import period_flow_physical as direct_force
    d2,adj,trace=direct_force.local_fields(data,m,t,f)
    assert np.max(abs(d2-d))<1.e-10
    # Check local Stein trace and transpose Jacobian independently.
    eps=1.e-3
    prod=np.zeros_like(f.q)
    tr=np.zeros(n)
    for mode in (0,1):
        delta=np.zeros_like(f.q);delta[:,:,mode]=eps
        der=(forces(f.q-2*delta)-8*forces(f.q-delta)+8*forces(f.q+delta)-forces(f.q+2*delta))/(12*eps)
        prod[:,:,mode]=(der*data[7]).sum(2)
        tr+=(der[:,:,mode]*f.covqu[:,:,mode]).sum((1,2))
    # Degree at most 6; central 7-point formula is exact in exact arithmetic.
    stencil=np.array([-1,9,-45,0,45,-9,1])/60.
    r=.013
    deriv=np.zeros(n);check=np.zeros(n)
    for j,c in enumerate(stencil):
        a=r*(j-3)
        force=forces(f.q+a*f.qdot)
        step=t*(dot(force,f.u+a*f.udot)-.5*t*dot(force,force))
        deriv+=c*step/r
        force=forces(f.q+a)
        test=t*(dot(force,f.u+a)-.5*t*dot(force,force))
        check+=c*test/r
    # Independent directional finite differences of the Gaussian Stein field
    # in each same-site pair. The integrated gradient is local, so its
    # divergence needs no off-diagonal block of the covariance.
    residual=np.zeros(n)
    for var in (0,1):
        for l in (0,1):
            for j,c in enumerate(stencil):
                if not c:continue
                x=f.q if not var else f.u
                x[:,:,l]+=r*(j-3)
                _,a,b,_,_=components(data,m,t,f)
                x[:,:,l]-=r*(j-3)
                part=f.covqu[:,:,l]*a[:,:,l] if var else (
                    f.varq[:,:,l]*a[:,:,l]+f.covqu[:,:,l]*b[:,:,l])
                residual+=(c/r)*part.sum((1,2))
    centered=dot(A,f.q-f.qhat)+dot(B,f.u-f.uhat)
    err=dict(m=m,K=K,seed=seed,y=np.max(abs(y-f.y)),thermal=np.max(abs(H-t*D-heat)),
          gaussian_stein=np.max(abs(centered-residual-(H-t*D-H0+t*D0))),
          phi=np.max(abs(deriv-phi)),grad=np.max(abs(check-(P+T).sum((1,2,3)))))
    _,s0=labels(data,m,0.)
    _,r0=predict(data,m,method='smooth')
    err['zero']=np.max(abs(s0['flow']-r0[:,0]))
    err['trace']=np.max(abs(trace-tr));err['adjoint']=np.max(abs(prod-adj))
    return err
def run():
    rows=[];tests=[]
    for m in (1,2,3):
        for K in (1,3,12,48):
            s=1601100000+10000*m+K
            z=pointwise(K,m,s)
            rows.append(z)
            print(z,flush=True)
    for j,k in enumerate([1,3,8]):
        for a,c in enumerate(['shared','independent']):
            s=1601200000+100*j+a
            z=linear(1,k,.62 if a else -.41,s,c)
            tests.append(z)
            print(z,flush=True)
    save('period_flow_pointwise',rows);save('period_flow_cubature',tests)
    assert max(max(list(z.values())[3:])for z in rows)<1.e-7
    assert max(max(z[k]for k in ('path','heat','clock','flow','force','force_clock','obs'))for z in tests)<1.e-6
if __name__=='__main__':run()
