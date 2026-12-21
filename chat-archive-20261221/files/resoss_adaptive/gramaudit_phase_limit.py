"""Integrate the deterministic small-noise moment limit and test its sign."""
from common import np,save,table
from scipy.integrate import solve_ivp
from coframe_system import Spec,unstack,stack
from phaseop import frame
from gramaudit_phase_erm import INIT,GAIN
from gramaudit_phase_slow import jac,second_at

def field(t,u,d):
    r=unstack(u[:4])
    P=u[4:20].reshape(4,4)
    B=u[20:24]
    M=u[24:88].reshape(4,4,4)
    V=u[88:].reshape(4,4)
    D=np.diag(np.repeat(np.array(d.gamma)*np.array(d.temperature),2))
    f,A=jac(r,GAIN[0],d)
    H=second_at(r,GAIN[0],d)
    C=M.reshape(4,16)@H.reshape(4,16).T
    p=A@P+P@A.T+D
    b=A@B+np.einsum('iab,ab->i',H,P)
    m=np.einsum('ia,abc->ibc',A,M)+A@M+M@A.T+2.*P@H@P
    v=A@V+V@A.T+C+C.T
    return np.r_[stack(f),p.ravel(),b,m.ravel(),v.ravel()]

def solve(d,steps,rtol):
    u=np.zeros(104)
    u[:4]=stack(INIT)[0]
    sol=solve_ivp(lambda t,x:field(t,x,d),(0.,d.tau),u,t_eval=steps,method='DOP853',
                  rtol=rtol,atol=rtol*1.e-7,max_step=d.tau/40.)
    if not sol.success:raise ArithmeticError(sol.message)
    return sol.y.T

def constants(d,u,slope):
    r=unstack(u[:4])
    P=u[4:20].reshape(4,4)
    B=u[20:24]
    M=u[24:88].reshape(4,4,4)
    V=u[88:].reshape(4,4)
    W=frame(r[None],P[None])[1][0]
    b=slope*np.sqrt(d.tau)*W@stack(1j*d.freq*r)
    L=np.linalg.inv(np.eye(4)+np.outer(b,b))
    J=np.einsum('ia,abc->ibc',W,W@M@W.T).reshape(4,16)
    residual=W@V@W.T-.5*J@J.T
    if np.linalg.eigvalsh(residual)[0]<-1.e-11:raise ArithmeticError('Invalid variance')
    q=W@B
    return dict(heat_signal=.5*q@L@q,lower=np.trace(L@residual@L),beta=np.linalg.norm(q),
                projected=np.trace(residual),total=np.trace(W@V@W.T),rho=np.linalg.norm(b),
                **{'bias'+str(i):x for i,x in enumerate(q)})

def run():
    rows=[]
    check=[]
    forecasts=table('gramaudit_phase_forecast')
    for m in (1,2,3):
        d=Spec(m=m,tau=.48)
        steps=np.r_[.000003,.000012,.000048,.00012,.00048,.00192,.00768,.03072,.12288,.48]
        a=solve(d,steps,1.e-10)
        b=solve(d,steps,2.e-12)
        e=abs(a-b).max()
        assert e<1.e-10
        x,y=INIT[0]
        f,g=GAIN[0]
        c=2.**(-.5*(m+1))
        coeff=-(1./3.)*d.gamma[0]*d.temperature[0]*f*g*c*c*m*m*(m-1)**2*abs(x)**(2*m-4)*y
        for j,t in enumerate(steps):
            v=unstack(b[j,20:24])[1]/t**3
            check.append(dict(m=m,tau=t,leading_real=coeff.real,leading_imag=coeff.imag,
                              scaled_real=v.real,scaled_imag=v.imag,discrepancy=abs(v-coeff)))
        if m>=2:
            short=[r['discrepancy']for r in check[-len(steps):][:4]]
            assert short[0]<1.e-6 and short[0]<.1*short[3]
        for slope in (0.,.05):
            z=constants(d,b[-1],slope)
            case='none'if slope==0. else 'finite'
            q=next(y for y in forecasts if y['scenario']==case and y['K']=='1024')
            check0=float(q['scaled_signal'])-z['heat_signal']if m==3 else ''
            check1=float(q['bridge'])/float(q['heat'])**2-z['lower']if m==3 else ''
            row=dict(m=m,slope=slope,tau=d.tau,integrator_diff=e,
                     extrap_signal=check0,extrap_lower=check1,**z)
            print(m,slope,z['heat_signal'],z['lower'],check0,check1,flush=True)
            rows.append(row)
    save('gramaudit_phase_limit',rows)
    save('gramaudit_phase_smalltime',check)

if __name__=='__main__':run()
