"""Check the saturated model against independent batched complex derivatives.
Uses stress cases outside the ordinary prior to exercise all mixed partials.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import argparse
from period_tangent_check import Dense
import period_tangent_bound as tb
from period_core import S
from period_shift import smooth

BASE=1610800000


def sat1(z):
    # Holomorphic continuation inside each fixed chamber. At the splice
    # both derivatives used by a complex step have the same boundary value.
    sign=np.sign(z.real)
    active=abs(z.real)>4.
    t=np.where(active,sign*z-4.,0.)
    return np.where(active,sign*(4.+t/(1.+t**4)**.25),z),(1.+t**4)**(-1.25)


class Bounded(Dense):
    def physical(self,u,theta):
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
                x,dx=sat1(q[:,0]);z,dz=sat1(q[:,1])
                f=np.column_stack([self.m*x**(self.m-1)*dx*z,x**self.m*dz])
                a=clk[:,t,self.group]*self.kappa+self.omega
                rv=self.a*(p-theta*self.h*(.5 if t==0 else 1.)*f)+self.b*xi[:,t]
                co,si=np.cos(a),np.sin(a)
                q,p=co*q+si*rv,co*rv-si*q
        return y.reshape(n,-1)

    def path(self,u,theta,full,v):
        n=self.n if full else self.n0
        delta=1.e-24
        z=np.broadcast_to(u,(n+1,self.n)).astype(complex)
        z[np.arange(n),np.arange(n)]+=1j*delta
        if not full:z[n,self.clock]-=1j*delta*v
        th=np.full((n+1,1),theta,dtype=complex)
        th[n,0]+=1j*delta
        y=self.physical(z,th)
        return y[-1].real,y[:n].imag.T/delta,y[-1].imag/delta

    def prescribed(self,y,mode):
        if mode!="resonant":return super().prescribed(y,mode)
        y0=y.reshape(1,self.K,2,2)
        zz=smooth(self.data,y0[...,0]+1j*y0[...,1],self.tau)[0]
        a=2.*np.pi*np.arange(S)/S
        c=np.stack([np.exp(1j*a),np.exp(1j*self.m*a)])
        q=np.sqrt(2.)*(zz[:,:,None]*c).real
        x,dx=sat1(q[:,0]);z,dz=sat1(q[:,1])
        f=np.stack([self.m*x**(self.m-1)*dx*z,x**self.m*dz],axis=1)
        r=1j*(f*c.conj()).mean(-1)/np.sqrt(2.)
        motion=1j*zz*self.data[5][0]
        D=self.data[2][0]*self.data[3][0]
        num=(r*motion.conj()).real/D
        den=abs(motion)**2/D
        if self.shared:
            beta=(num.sum(-1)/(1.+den.sum(-1)))[:,None]
        else:
            beta=num/(1.+den)
        return np.repeat(np.sqrt(self.h)*beta,S,axis=0).ravel()

    def check_bound(self,theta,mode,div):
        u=self.u
        y,J,b,A,alpha,w,wc,v=self.control(u,theta,mode,True)
        yref,info=tb.diagnostics(self.data,self.m,theta,self.tau,mode=mode)
        terms={
            "readout":np.max(np.abs(y-yref.ravel().view(float))),
            "energy":abs(info["energy"][0]-wc@wc),
            "logdet":abs(info["logdet"][0]-np.linalg.slogdet(A)[1]),
            "prior":abs(info["thermal"][0]+info["sensor"][0]+info["clock"][0]-wc@u),
            "norm_error":info["norm_error"][0],
            "constraint_error":info["constraint_error"][0]
        }
        # Independent directional log-volume derivative with fixed direction.
        def ld(t):
            M=self.path(u-t*wc,theta+t,mode=="all",v)[1]
            return .5*np.linalg.slogdet(M@M.T)[1]
        dt=1.e-4
        lv=(8.*(ld(dt)-ld(-dt))-(ld(2*dt)-ld(-2*dt)))/(12.*dt)
        terms["log_volume"]=abs(lv-info["log_volume"][0])
        P=np.eye(len(w))-J.T@np.linalg.solve(A,J)
        a=np.zeros((len(w),len(u)))
        a[:,:len(w)]=P
        # Directional central differences of the complex-step primal derivatives
        # give the projected Hessian without differencing two similar outputs.
        def first(t):
            return (self.physical(u+(t+1.e-24j)*a,theta).imag.sum(0)@alpha)/1.e-24
        step=1.e-4
        curv=(8.*(first(step)-first(-step))-(first(2*step)-first(-2*step)))/(12.*step)
        terms["curvature"]=abs(curv-info["curvature"][0])
        terms["score"]=abs(wc@u-curv-lv-info["score"][0])
        if div:
            h=1.e-4
            total=0.
            for j in range(len(u)):
                if j>=self.n0 and mode=="heat":continue
                a=u.copy();b=u.copy()
                a[j]+=h;b[j]-=h
                total+=(self.control(a,theta,mode)[j]-self.control(b,theta,mode)[j])/(2.*h)
            terms["divergence"]=abs(total-info["log_volume"][0]-info["curvature"][0])
        return terms


def run(div=True):
    err={}
    for m in (1,2,3):
        for clock in ("shared","independent"):
            for K in (1,2):
                d=tb.draws(1,K,m,BASE+100*m+10*K+int(clock=="shared"),clock=clock)
                d[0][0]=[4.7,-4.5] if K==1 else [-4.85,5.1]
                model=Bounded(d,m,tau=.12)
                for mode in ("heat","smooth","resonant","all"):
                    do_div=div and m==3 and K==1 and clock=="shared" and mode in ("resonant","all")
                    e=model.check_bound(.043 if K==1 else -.035,mode,do_div)
                    for k,v in e.items():err[k]=max(err.get(k,0.),float(v))
        print("bounded stress through m",m,err,flush=True)
    assert max(err.values())<3.e-6,err


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--skip-divergence",action="store_true")
    run(not parser.parse_args().skip_divergence)
