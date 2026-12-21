"""A no-training reference with phase-resolved thermal and bridge covariance."""
from orbit_harmonic import *
from coframe_proxy import side,real_moment,asreal
@lru_cache(24)
def weighted_heat(d,order):
    s=standard_moments(d,order)
    diag=side(d,0.,True)[0]
    B=[side(d,0.,True)[1]]
    for j in range(1,order+1):
        x=side(d,2*j,True)[1]
        y=side(d,-2*j,True)[1]
        B.extend([.5*(x+y),-.5j*(x-y)])
    B=np.stack(B)
    V=np.zeros((len(s),d.K,4,4))
    for i in range(2):
        v=B[:,:,i]
        a=diag[i]*s[:,:1]
        V[:,:,2*i,2*i]=.5*(a+v.real)
        V[:,:,2*i+1,2*i+1]=.5*(a-v.real)
        V[:,:,2*i,2*i+1]=V[:,:,2*i+1,2*i]=.5*v.imag
    return V
def pure_cov(g,a,d,J):
    F=fejer(J)
    den=standard_moments(d,J-1)[:,0]@F
    H=(F.T@weighted_heat(d,J-1).reshape(2*J-1,-1)).reshape(J,d.K,4,4)
    Q=(F.T@weighted_cov(d,J-1).reshape(2*J-1,-1)).reshape(J,d.K*2*d.m,-1)
    U=a['W'][:,None]@asreal(g['A'],g['B'])
    D=a['W']@a['D']
    out=[]
    for j in range(J):
        if den[j]<1.e-9:
            out.append(np.broadcast_to(np.eye(4),a['W'].shape));continue
        C=(U@H[j]@U.transpose(0,1,3,2)).sum(1)
        V=D@Q[j]@D.transpose(0,2,1)
        out.append((C+V)/den[j])
    return np.stack(out,1)
def pure(g,a,d,J):
    C=pure_cov(g,a,d,J)
    x=C.reshape(-1,4,4)-np.eye(4)
    return vector(np.zeros((len(x),4)),x).reshape(len(C),J,14)
def verify():
    from numpy.polynomial.hermite_e import hermegauss
    rows=[]
    for key in 'ABCDEGH':
        d=DESIGNS[key];J=5
        z,t=conditions(12,3940000000+10000*'ABCDEFGH'.index(key))
        g,a=input_data(z,t,d)
        Y=pure_cov(g,a,d,J)
        w=standard_moments(d,J-1)[:,0]@fejer(J)
        total=abs((Y*w[None,:,None,None]).sum(1)-np.eye(4)).max()
        lo=np.linalg.eigvalsh(Y).min()
        b,w=hermegauss(144);w/=np.sqrt(2.*np.pi)
        h=clock_std(d)
        F=basis(h*b,J-1)
        idx=np.arange(d.K*S)
        p=idx/len(idx)
        err=0.
        for i,u in enumerate(d.freq):
            angles=2.*np.pi/S*idx+h*b[:,None]*p[None]
            y=np.exp(-2.*u*u*h*h*p*(1.-p)-2j*u*angles)
            b0=d.factors[1][i]**2/2.
            o=-b0*(F.T@(w[:,None]*y)).reshape(len(F.T),d.K,S).sum(2)
            C=weighted_heat(d,J-1)[:,:,2*i:2*i+2,2*i:2*i+2]
            diff=o-(C[:,:,0,0]-C[:,:,1,1]+2j*C[:,:,0,1])
            err=max(err,abs(diff).max())
        row=dict(group=key,collapse=total,heat=err,low=lo)
        print(row,flush=True);rows.append(row)
        assert max(total,err)<1.e-8 and lo>0.
    save('orbit_analytic_check',rows)
if __name__=='__main__':verify()
