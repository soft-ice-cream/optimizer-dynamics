"""Algebra, ordinary sinusoid fit counterexample, and deterministic quadrature checks."""
from common import np,read,record,save
import harmonic_alt as ha
import five_oracle as fo
from scipy.optimize import least_squares
from scipy.linalg import eigh

def err(x,y):return float(np.max(np.abs(x-y)))
def errors(x,y):return [err(a,b) for a,b in zip(x,y)]

def equivalence():
    g=np.random.default_rng(1360300000)
    y=g.standard_normal((256,ha.N))*.37+g.normal(size=(256,2))@ha.C.T
    out=dict(kernel=err(ha.A,fo.A),rank=np.linalg.matrix_rank(ha.FIT),
             slope_gram=np.linalg.eigvalsh(ha.Z.T@ha.Z))
    base=fo.stats(y)
    truth=fo.from_stats(*base)
    for name,f in (('ols',ha.unpack_fit(*ha.fit(y))),('dft',ha.unpack_fourier(*ha.fourier(y)))):
        out[name]=errors(base,f)
        out[name+'_readout']=errors(truth,fo.from_stats(*f))
        assert max(out[name]+out[name+'_readout'])<1.e-8
    assert out['rank']==4
    return out

def witness():
    j=ha.K
    x=np.array([1.15,-.6])
    z=ha.C@x
    jac=np.column_stack((ha.C,np.ones(ha.N),ha.CD@x))
    basis=np.linalg.qr(jac)[0]
    h=ha.CD@ha.J@x
    h-=basis@(basis.T@h)
    h/=np.linalg.norm(h)
    t=1.5
    y=z[None]+np.array([[-t],[t]])*h
    def pars(a):return a[0]*np.cos(a[3]*j)+a[1]*np.sin(a[3]*j)+a[2]
    def deriv(a):
        s=np.sin(a[3]*j);c=np.cos(a[3]*j)
        return np.column_stack((c,s,np.ones_like(s),j*(a[1]*c-a[0]*s)))
    p0=np.r_[x,0.,ha.W]
    fitted=[]
    for v in y:
        for off in [0.,.001,-.001]:
            f=least_squares(lambda p:pars(p)-v,p0+[0.,0.,0.,off],jac=deriv,
                            xtol=1.e-15,ftol=1.e-15,gtol=1.e-14,x_scale='jac')
            fitted.append(f.x)
    m,r=fo.factors(y)
    dr=r[1]-r[0]
    partner=ha.C@(1.5*dr/np.linalg.norm(dr))
    u,v=fo.factors(partner[None])
    edge=(m@v.T+r@u.T).ravel()
    out=dict(jac_orthogonality=abs(jac.T@h).max(),ZTh=ha.Z.T@h,t=t,
             least_squares_max_error=abs(np.array(fitted)-p0).max(),target=p0,
             sse=ha._power(y-z),m=m,r=r,edge=edge)
    assert out['least_squares_max_error']<1.e-7
    assert err(m[0],m[1])<1.e-10 and abs(edge[1]-edge[0])>1.
    return out

def inner(A,B,coef):
    a,b,c,d=[coef[k] for k in 'abcd']
    GA,GB=ha.C.T@A,ha.C.T@B
    ZA,ZB=A-ha.C@GA/fo.M,B-ha.C@GB/fo.M
    return 2*(a*b*np.sum(ZA*ZB)+a*c*np.sum(GA*GB)+d*d*np.trace(GA@GB))

def leading():
    # Only the analytic quadrature moments of the uncoupled limit are reused.
    coef=read('five_oracle_information')['fine']['projected_moments']['full']
    A=ha.A;B=ha.CD/ha.S
    s=inner(A,A,coef);t=inner(B,B,coef);c=inner(A,B,coef)
    out=dict(full=s,raw_frequency_derivative=t,cross=c,error=inner(A-B,A-B,coef),
             squared_cosine=c*c/(s*t),lost=1.-c*c/(s*t),coef=coef)
    assert abs(s-fo._information(coef,'full')['total'])<1.e-7
    return out

def rankcheck():
    rows=[]
    for eps in (0.,.00375,.06):
        sig,V,D,e,U=ha.operator(eps)
        s2,V2,D2,e2,U2=ha.operator(eps,8)
        d,g,b,o=ha.discrete(eps)
        if eps==0:
            assert err(b[::2]@ha.V,ha.A)<1.e-10
            assert err(g,ha.INIT*(ha.V@ha.V.T))<1.e-10
            assert np.max(abs(o))<1.e-10
        out=dict(eps=eps,cov_diff=err(V,V2),deriv_diff=err(D,D2),
                 info_abs_diff=abs(e@e-e2@e2),eig_residual=np.max(abs(D@U-V@U*e)),
                 orthog=err(U.T@V@U,np.eye(ha.N)),
                 centered_cross=np.max(abs(d[::2]-ha.C)),
                 impulse_vs_zero=np.max(abs(b[::2]@ha.V-ha.A)))
        for r in (2,4,5,8,12,24,ha.N):
            out['rank'+str(r)]=e[:r]@e[:r]
        for basis in ('ls','ends','split','frame'):
            H=ha.prepare(eps,basis)[0]
            a=eigh(H.T@D@H,H.T@V@H,eigvals_only=True)
            out['restricted_'+basis]=a@a
            assert a@a <= e[:len(a)]@e[:len(a)]+1.e-7
        if eps==0:
            assert abs(out['restricted_ls']-out['rank192'])<1.e-7
        assert out['info_abs_diff']<1.e-6 and out['eig_residual']<1.e-8
        rows.append(out)
    return rows

if __name__=='__main__':
    out=dict(equivalence=equivalence(),witness=witness(),leading=leading())
    rows=rankcheck()
    record('harmonic_alt_check',out)
    save('harmonic_alt_bilinear',rows)
    print(out,rows,flush=True)
