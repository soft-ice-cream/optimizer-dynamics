"""Independent dense tangent and divergence checks for period_tangent.py."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from time import perf_counter
import argparse
import period_tangent as tangent
from period_core import S,P,TAU

BASE=1610100000


class Dense:
    def __init__(self,data,m,tau=TAU):
        self.data=data
        self.m=m
        self.tau=tau
        self.K=data[7].shape[1];self.steps=S*self.K
        self.coef=tangent.quadrature(m)
        self.shared=bool(tangent.mask(data)[0])
        self.group=np.array([0,0 if self.shared else 1],dtype=int)
        self.nc=1 if self.shared else 2
        self.n0=2*self.steps+4*self.K
        self.n=self.n0+self.nc*self.steps
        self.eta=slice(0,2*self.steps)
        self.sensor=slice(2*self.steps,self.n0)
        self.clock=slice(self.n0,self.n)
        self.h=tau/self.steps
        self.q,self.p,F,g,det,nu,self.sigma=[d[0] for d in data[:7]]
        self.a=np.exp(-2.*self.h*g)
        self.b=np.sqrt(F*(1.-self.a*self.a))
        self.kappa=np.sqrt(self.h)*nu
        self.omega=np.array([1.,m])*2*np.pi/S+self.h*det
        self.u=np.r_[data[7][0].transpose(0,2,1).ravel(),data[9][0].ravel(),
                     data[8][0,:,:self.nc,:].transpose(0,2,1).ravel()]

    def prescribed(self,y,mode):
        yy=y.reshape(1,self.K,2,2)
        ys=yy[...,0]+1j*yy[...,1]
        v=tangent._speed(self.data,self.m,ys,self.tau,mode,np.array([self.shared]))
        return np.repeat(v[0,:,:self.nc],S,axis=0).ravel()

    def path(self,u,theta,full,v):
        """Dense direct forward derivatives of Y in each input coordinate."""
        m=self.m
        n=self.n if full else self.n0
        dt=np.result_type(u,theta)
        q=self.q.astype(dt);p=self.p.astype(dt)
        dq=np.zeros((2,n+1),dtype=dt);dp=np.zeros_like(dq)
        y=np.zeros((self.K,2,2),dtype=dt)
        jac=np.zeros((self.K,2,2,n+1),dtype=dt)
        clk=u[self.clock].reshape(self.steps,self.nc)
        thermal=u[self.eta].reshape(self.steps,2)
        err=u[self.sensor].reshape(self.K,2,2)
        a=clk[:,self.group]*self.kappa+self.omega
        co=np.cos(a);si=np.sin(a)
        da=np.zeros((2,n+1),dtype=dt)
        for k in range(self.K):
            y[k]=err[k]*self.sigma[:,None]
            for j in range(4):
                jac[k,j//2,j%2,self.sensor.start+4*k+j]=self.sigma[j//2]
            for j in range(S):
                t=k*S+j
                if j%2==0:
                    y[k]+=self.coef[:,:,j]*q[:,None]
                    jac[k]+=self.coef[:,:,j,None]*dq[:,None,:]
                # Derive powers directly via differentiating products.
                z=q[0]**(m-1)
                dz=(m-1)*q[0]**max(m-2,0)*dq[0]
                f=np.array([m*z*q[1],z*q[0]])
                df=np.stack([m*(z*dq[1]+q[1]*dz),z*dq[0]+q[0]*dz])
                wh=self.h*(.5 if t==0 else 1.)
                rv=self.a*(p-theta*wh*f)+self.b*thermal[t]
                dr=self.a[:,None]*(dp-theta*wh*df)
                dr[:,-1]-=self.a*wh*f
                dr[0,2*t]+=self.b[0];dr[1,2*t+1]+=self.b[1]
                da.fill(0.)
                for l in range(2):
                    r=self.nc*t+self.group[l]
                    if full:da[l,self.n0+r]=self.kappa[l]
                    else:da[l,-1]=-self.kappa[l]*v[r]
                q,p=co[t]*q+si[t]*rv,co[t]*rv-si[t]*q
                dq,dp=(co[t,:,None]*dq+si[t,:,None]*dr+da*p[:,None],
                       co[t,:,None]*dr-si[t,:,None]*dq-da*q[:,None])
        jac=jac.reshape(-1,n+1)
        return y.ravel(),jac[:,:-1],jac[:,-1]

    def physical(self,u,theta):
        """Vectorized primal only. Batch of perturbed physical noises."""
        n=len(u)
        dt=np.result_type(u,theta)
        q=np.broadcast_to(self.q,(n,2)).astype(dt)
        p=np.broadcast_to(self.p,(n,2)).astype(dt)
        y=u[:,self.sensor].reshape(n,self.K,2,2)*self.sigma[:,None]
        xi=u[:,self.eta].reshape(n,self.steps,2)
        clk=u[:,self.clock].reshape(n,self.steps,self.nc)
        for k in range(self.K):
            for j in range(S):
                t=k*S+j
                y[:,k]+=self.coef[:,:,j]*q[:,:,None]
                f=np.column_stack([self.m*q[:,0]**(self.m-1)*q[:,1],q[:,0]**self.m])
                a=clk[:,t,self.group]*self.kappa+self.omega
                rv=self.a*(p-theta*self.h*(.5 if t==0 else 1.)*f)+self.b*xi[:,t]
                co,si=np.cos(a),np.sin(a)
                q,p=co*q+si*rv,co*rv-si*q
        return y.reshape(n,-1)

    def control(self,u,theta,mode,terms=False):
        full=mode=="all"
        v=np.zeros(self.nc*self.steps)
        if mode not in ("heat","all"):
            vals=self.physical(u[None],theta)[0]
            v=self.prescribed(vals,mode)
        y,J,b=self.path(u,theta,full,v)
        A=J@J.T
        alpha=np.linalg.solve(A,b)
        w=J.T@alpha
        wc=w if full else np.r_[w,v]
        if not terms:return wc
        return y,J,b,A,alpha,w,wc,v

    def check(self,theta,mode,finite=True):
        data=self.data
        y_ref,outs=tangent.diagnostics(data,self.m,theta,tau=self.tau,mode=mode)
        u=self.u
        y,J,b,A,alpha,w,wc,v=self.control(u,theta,mode,True)
        P0=np.eye(len(w))-J.T@np.linalg.solve(A,J)
        # D log det(A)/2 by independent complex step through J.
        step=1.e-24
        Jd=self.path(u-1j*step*wc,theta+1j*step,mode=="all",v)[1].imag/step
        log_volume=np.trace(np.linalg.solve(A,Jd@J.T))
        terms={
            "thermal":wc[self.eta]@u[self.eta],
            "sensor":wc[self.sensor]@u[self.sensor],
            "clock":wc[self.clock]@u[self.clock],
            "log_volume":log_volume,
            "energy":wc@wc,
            "clock_energy":wc[self.clock]@wc[self.clock],
            "logdet":np.linalg.slogdet(A)[1]
        }
        result={k:abs(outs[k][0]-f) for k,f in terms.items()}
        result["constraint_error"]=max(np.max(abs(J@w-b)),outs["constraint_error"][0])
        result["readout"]=np.max(abs(y_ref[0].ravel().view(float)-y))
        result["norm_error"]=outs["norm_error"][0]
        if finite:
            # Projected Hessian trace by direct 4-point differences of the
            # physical system along the columns of the dense projector.
            def trace(delta):
                total=np.zeros_like(y)
                for start in range(0,len(w),128):
                    part=P0[start:start+128]
                    aug=np.zeros((len(part),len(u)))
                    aug[:,:len(w)]=part
                    part2=self.physical(u+delta*aug,theta)+self.physical(u-delta*aug,theta)
                    total+=(part2-2*y).sum(0)
                return total@alpha/delta**2
            curvature=(4.*trace(.02)-trace(.04))/3.
            result["curvature"]=abs(outs["curvature"][0]-curvature)
            result["score"]=abs(outs["score"][0]-(wc@u-log_volume-curvature))
        return result

    def divergence(self,theta,mode,h=1.e-4):
        """Do not freeze prescribed v(Y) on perturbed observations."""
        y,outs=tangent.diagnostics(self.data,self.m,theta,tau=self.tau,mode=mode)
        u=self.u
        div=0.;div_v=0.
        for j in range(len(u)):
            if mode=="heat" and j>=self.n0:continue
            a=u.copy();b=u.copy()
            a[j]+=h;b[j]-=h
            val=(self.control(a,theta,mode)[j]-self.control(b,theta,mode)[j])/(2.*h)
            div+=val
            if j>=self.n0:div_v+=val
        expected=outs["log_volume"][0]+outs["curvature"][0]
        return abs(div-expected),div_v


def audit(m,K,theta,clock,mode,seed):
    model=Dense(tangent.draws(1,K,m,seed,clock=clock),m)
    return model.check(theta,mode,finite=K<=3)


def verify(include_divergence=True):
    errors={}
    checks=0
    for m in (1,2,3):
        for clock in ("shared","independent"):
            for K,theta in ((1,-.19),(3,.23),(12,.13),(12,0.)):
                seed=BASE+1000*m+10*K+int(clock=="shared")+10000*int(theta==0.)
                model=Dense(tangent.draws(1,K,m,seed,clock=clock),m)
                for mode in ("heat","smooth","all"):
                    r=model.check(theta,mode,finite=K<=3)
                    for k,v in r.items():errors[k]=max(errors.get(k,0.),v)
                    checks+=1
    print("dense checks",checks,"max absolute errors",errors,flush=True)
    if include_divergence:
        for m,clock in ((1,"independent"),(2,"shared"),(3,"independent")):
            model=Dense(tangent.draws(1,1,m,BASE+30000+m,clock=clock),m)
            for mode in ("heat","smooth","all"):
                a,b=model.divergence(.21,mode)
                print("finite divergence",m,clock,mode,a,"clock derivative alone",b,flush=True)
                errors["divergence"]=max(errors.get("divergence",0.),a)
    for k,v in errors.items():
        tol=3.e-6 if k in ("score","curvature","divergence") else 1.e-8
        assert v<tol,(k,v,tol)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--skip-divergence",action="store_true")
    args=parser.parse_args()
    verify(not args.skip_divergence)
