"""CPU checks of first-response witnesses for a single real displacement record.

The algebraic stage uses deterministic trajectory differencing and the measurement
prior. The simulation stage uses fresh, disjoint physical data. It does not fit
weights or select a window after looking at outcomes.
"""
from common import np, ROOT, record, save
import micro_corrector as mc
import strong_linear as sl
import independent_theory as it
import sensor_avg as sa
import sensor_score as ss
from scipy.stats import binom, binomtest


P = 16
PERIODS = 12
N = PERIODS*P
INDEX = np.arange(N)
PERIOD = INDEX//P
TIME = INDEX/P
ANGLE = 2*np.pi*TIME
OMEGA = np.pi/16
THIRD = 1./(64*np.sin(2*OMEGA))
DC = -1./(64*np.tan(OMEGA))
KEYS = ("dc", "third", "fourth", "cross", "earliest")
SCENARIOS = tuple(sl.CASES_SL)
SEQUENCE = tuple((f"weak_{i}", .06/4**i, 1., 128) for i in range(2, 6))
SOURCES = 32768
BLOCK = 4096
CAL = 1024


def pair(k):
    return np.column_stack([np.cos(k*ANGLE), -np.sin(k*ANGLE)])


def residual(x, nuisance):
    return x-nuisance@np.linalg.lstsq(nuisance, x, rcond=None)[0]


C = np.column_stack([pair(1), pair(2)])
Z = np.column_stack([C, TIME[:, None]*C])
Z1 = np.column_stack([np.ones(N), Z])
dc = residual(np.ones(N), Z)
dc /= np.linalg.norm(dc)
G3 = residual(pair(3), Z1)
G4 = residual(pair(4), np.column_stack([Z1, pair(3)]))
P3 = np.linalg.qr(G3, mode="reduced")[0]
P4 = np.linalg.qr(G4, mode="reduced")[0]

# Disjoint windows keep the measurement contractions exact under the specified noise law.
I_A = PERIOD == 5
I_D = np.isin(PERIOD, (0, 1, 10, 11))
I_H = ~(I_A | I_D)
AK = np.exp(-1j*ANGLE)*(2/P)*I_A
w = (PERIOD-5.5)*I_D
SD = np.sum(w[::P]**2)
DK = np.exp(-1j*ANGLE)*(2/P)*w/SD
HG = residual(pair(3)[I_H], Z1[I_H])
HK = np.zeros(N, dtype=complex)
HK[I_H] = np.array([1., 1j])@np.linalg.pinv(HG)
MATRIX = np.column_stack([dc, P3, P4, AK.real, AK.imag, DK.real, DK.imag, HK.real, HK.imag])
# Additional information bound using the uniform initial phase law. Unlike the disjoint
# witness, this one uses orthogonal Fourier channels over all 12 periods.
DENOM=float(np.sum((np.arange(PERIODS)-(PERIODS-1)/2.)**2))
ALL_A=(2./N)*np.exp(-1j*ANGLE)
ALL_D=(2./(P*DENOM))*np.exp(-1j*ANGLE)*(PERIOD-(PERIODS-1)/2.)
ALL_H=(2./N)*np.exp(-3j*ANGLE)
ORTHO=np.column_stack([v for k in (ALL_A,ALL_D,ALL_H) for v in (k.real,k.imag)])


def extra(y):
    """All-period third harmonic witness orthogonal to the carrier sigma field at h=0."""
    x=np.asarray(y,dtype=float)
    if x.shape[-2:]==(PERIODS,P):x=x.reshape(*x.shape[:-2],N)
    if x.shape[-1]!=N:raise ValueError("Expected 192 single-sensor samples")
    u=x@ORTHO
    a,d,h=[u[...,j]+1j*u[...,j+1] for j in (0,2,4)]
    return (d*h.conj()*a*a).imag


def features(y):
    """No fitted parameters. Supports [...,12,16] and [...,192]. Scores are uncalibrated."""
    a = np.asarray(y, dtype=float)
    if a.shape[-2:] == (PERIODS, P):
        a = a.reshape(*a.shape[:-2], N)
    if a.shape[-1] != N:
        raise ValueError("Expected 12 complete periods at 16 real samples per period")
    u = a@MATRIX
    A, D, H = [u[..., i]+1j*u[..., i+1] for i in (5, 7, 9)]
    return np.stack([u[..., 0]**2, (u[..., 1:3]**2).sum(-1), (u[..., 3:5]**2).sum(-1),
                     (D*H.conj()*A*A).imag, a[..., 0]*a[..., 1]], axis=-1)


def sigma_moment(j):
    return (.16**(j+1)-.018**(j+1))/((.16-.018)*(j+1))


def exact():
    s2, s4, s6, s8 = (sigma_moment(j) for j in (2,4,6,8))
    m, v, ek = it.MEAN, it.MOM2, it.EK2
    coeff = {
        "dc": ek*(DC**2*v*dc.sum()**2 + .5*THIRD**2*m**2*np.sum((dc@pair(3))**2)),
        "third": ek*.5*THIRD**2*m**2*np.sum(G3**2),
        "fourth": 0.,
        "cross": ek*2*THIRD*v*m,
    }
    var = {
        "dc": P*P*(3*s4-s2*s2),
        "third": P*P*(8*s4-4*s2*s2),
        "fourth": P*P*(8*s4-4*s2*s2),
        "cross": (2/SD)*P*np.sum(abs(HK)**2)*(4*v*s4+32*m*s6+32*s8),
    }
    # Initial actions and angles on a product cubature exact for the contributing monomials.
    z = mc.initial_rule()
    x = mc.real(z)
    a, b = z.T
    M = mc.matrices()
    V = M["V"][INDEX%P]
    r = mc.quad(M["R"], x)
    deriv0 = r@(V*TIME[:,None]).T
    deriv = deriv0 + np.einsum("rij,ni,nj->nr", M["X2"][INDEX%P], x, x)
    A = x@V.T@AK
    D = deriv@DK
    H = deriv@HK
    direct = ek*np.mean(features(deriv),0)
    direct[3] = ek*np.mean((D*H.conj()*A**2).imag)
    side = DC*abs(a[:, None])**2 + np.real(THIRD*(a*b)[:, None]*np.exp(3j*ANGLE))
    errors = dict(
        amplitude=float(abs(A-np.sqrt(2.)*a).max()),
        slope=float(abs(D-1j*a.conj()*b).max()),
        harmonic3=float(abs(H-THIRD*a*b).max()),
        force=float(abs(residual((deriv-side).T,Z)).max()),
        uncorrected=float(abs(deriv0@HK).max()),
        constant=float(max(abs(v.sum()) for v in [AK,DK,HK])),
        gram=float(abs(HK@Z1).max()),
        quadratic=float(abs(np.real(DK@(TIME**2*np.cos(ANGLE)))-95./8.)),
        prior=float(max(abs(coeff[key]-direct[i]) for i,key in enumerate(coeff))),
    )
    def signal(t):
        physical, low = mc.free_paths(z, t)
        paths = np.concatenate([physical[None,:], low], axis=0)
        return features(paths).mean(1)
    zero = signal(0.)
    def central(t):
        return ek*(.5*(signal(t)+signal(-t))-zero)/t**2
    rich = (4*central(.00025)-central(.0005))/3.
    checks = []
    for i,key in enumerate(coeff):
        target = coeff[key]
        rows = rich[:,i]
        checks.append(dict(key=key, coefficient=target, null_sd=np.sqrt(var[key]),
                           normalized=target/np.sqrt(var[key]), direct=direct[i], physical=rows[0],
                           raw=rows[1], first=rows[2], second=rows[3]))
        errors[key] = float(abs(rows-target*np.array([1.,0.,1.,1.])).max())
    assert max(errors.values()) < 1.e-8
    save("witness_local", checks)
    record("witness_exact", dict(errors=errors, dc_sum=dc.sum(), dc_lower=ek*(m*DC*dc.sum())**2,
                                  gram3=G3.T@G3, h_norm2=np.sum(abs(HK)**2), D_sum=SD, moment2=s2,
                                  moment4=s4, moment6=s6, moment8=s8,
                                  dc_scale=DC, third_scale=THIRD))
    def extra_signal(t):
        physical,low=mc.free_paths(z,t)
        return extra(np.concatenate([physical[None,:],low],axis=0)).mean(1)
    zero_extra=extra_signal(0.)
    def extra_central(t):
        return ek*(.5*(extra_signal(t)+extra_signal(-t))-zero_extra)/t**2
    extra_rich=(4*extra_central(.00025)-extra_central(.0005))/3.
    extra_dir=[ek*np.mean(((q@ALL_D)*(q@ALL_H).conj()*(x@V.T@ALL_A)**2).imag)
               for q in (deriv0,deriv)]
    extra_var=(8/(PERIODS*DENOM))*(4*v*s4+32*m*s6/PERIODS+32*s8/PERIODS**2)
    expected=coeff["cross"]
    extra_gram=(P*ORTHO.T)@ORTHO
    extra_err=dict(
        gram=abs(extra_gram-np.diag(np.repeat([2/PERIODS,2/DENOM,2/PERIODS],2))).max(),
        carrier=abs(ALL_H.reshape(PERIODS,P)@C[:P]).max(),
        constant=abs(ORTHO.sum(0)).max(),
        direct=abs(np.asarray(extra_dir)-np.array([0.,expected])).max(),
        difference=abs(extra_rich-expected*np.array([1.,0.,1.,1.])).max())
    drift_b=ek*m*m
    drift_var=16*(2*s4-s2*s2)/DENOM**2
    drift_k=drift_b/np.sqrt(drift_var)
    both_k=np.sqrt(drift_k**2+expected**2/extra_var)
    extra_err["carrier_slope"]=max(abs(ek*np.mean(abs(q@ALL_D)**2)-drift_b) for q in (deriv0,deriv))
    assert max(extra_err.values())<1.e-8
    # Fixed calibration, at local sample-size factor v chosen so the slope-only shift is 2.
    from scipy.stats import beta
    from scipy.special import ndtr,ndtri
    k=int(.05*(CAL+1))
    U=beta(k,CAL+1-k)
    def power(theta):
        return U.expect(lambda u:ndtr(ndtri(u)+theta),epsabs=1.e-12,epsrel=1.e-12)
    p0=power(2.)
    p1=power(2.*both_k/drift_k)
    record("witness_information",dict(coefficient=expected,null_sd=np.sqrt(extra_var),
        normalized=expected/np.sqrt(extra_var),information_gap=expected**2/extra_var,
        direct_raw=extra_dir[0],direct_physical=extra_dir[1],difference_physical=extra_rich[0],
        difference_raw=extra_rich[1],difference_first=extra_rich[2],difference_second=extra_rich[3],
        errors=extra_err,slope_denominator=DENOM,slope_energy_b=drift_b,slope_energy_sd=np.sqrt(drift_var),
        slope_energy_K=drift_k,combined_K=both_k,relative_gain=both_k/drift_k-1.,
        cal=CAL,k=k,v=2./drift_k,limit_power_slope=p0,limit_power_combined=p1))
    print("witness checks",max(errors.values()), [(q["key"],q["normalized"]) for q in checks],flush=True)


def draw_physical(seed,eps,lam):
    return np.stack([features(sl.physics(BLOCK,seed,eps,lam*s,bool(s))) for s in (1.,-1.,0.)],axis=1)


def draw_low(seed,eps,lam):
    # Use nonoverlapping mother draws across the blocks and common sources across all branches.
    y=mc.draw(BLOCK,seed,eps,lam,orders=(0,1,2))
    out={k:features(y[o]) for o,k in enumerate(("raw","first","second"))}
    del y
    q=mc.draw(BLOCK,seed,eps,lam,orders=(2,),thermal=True,damping=True)
    out["second_heat_damp"]=features(q[2])
    return out


def response():
    rows=[]
    for i,(case,eps,lam,n) in enumerate(SCENARIOS+SEQUENCE):
        seed=990000000+100000*i
        dst=ROOT/("witness_response_"+case+".npz")
        count=SOURCES if i < 3 else SOURCES//2
        if not dst.exists():
            vals={}
            for b in range(count//BLOCK):
                s=seed+1000*b
                z=draw_low(s+30000,eps,lam)
                z["physical"]=draw_physical(s,eps,lam)
                for k,data in z.items():
                    assert data.shape==(BLOCK,3,len(KEYS)) and np.isfinite(data).all()
                    vals.setdefault(k,[]).append(data)
            np.savez_compressed(dst,**{k:np.concatenate(v) for k,v in vals.items()})
        with np.load(dst,allow_pickle=False) as f:
            for name in f.files:
                X=f[name]
                assert X.shape==(count,3,len(KEYS))
                for j,key in enumerate(KEYS):
                    pos,minus,neg=X[:,:,j].T
                    diff=.5*(pos+minus)-neg
                    se=diff.std(ddof=1)/np.sqrt(len(diff))
                    d=(lam*eps)**2
                    sd=neg.std(ddof=1)
                    # Each training orientation is the sign of a 2048-mother, 6144-path contrast.
                    w=diff.reshape(-1,2048).mean(1)
                    rows.append(dict(case=case,eps=eps,lam=lam,n=n,method=name,key=key,N=len(diff),
                        shift=diff.mean(),normalized_coefficient=diff.mean()/d,se_coefficient=se/d,
                        null_sd=sd,standardized=diff.mean()/(sd*d),group_shift=diff.mean()*np.sqrt(n)/sd,
                        approx_se=se*np.sqrt(n)/sd,positive_runs=(w>0.).sum(),runs=len(w),
                        iid=pos.var(ddof=1)+neg.var(ddof=1),pair=(pos-neg).var(ddof=1),
                        triple=diff.var(ddof=1)))
        print("response",case,flush=True)
    save("witness_response",rows)


def directions():
    """Compare signs from balanced affine logistic fits under the same retained-path budget.

    This is secondary analysis of the saved source blocks. Independent training replications
    use disjoint source indices within each row. Rows may share mothers across methods and
    budgets. Ridge and intercept affect the magnitudes but leave this sign unchanged.
    """
    gaps=[];runs=[];changes=[]
    j=KEYS.index("cross")
    for i,(case,eps,lam,n) in enumerate(SCENARIOS+SEQUENCE):
        d=(eps*lam)**2
        with np.load(ROOT/("witness_response_"+case+".npz"),allow_pickle=False) as f:
            y={key:f[key][:,:,j] for key in ("physical","raw","first","second","second_heat_damp")}
        contrast={key:(.5*(a[:,0]+a[:,1])-a[:,2])/d for key,a in y.items()}
        for key in ("first","second","second_heat_damp"):
            change=contrast[key]-contrast["raw"]
            bias=contrast[key]-contrast["physical"]
            gaps.append(dict(case=case,method=key,N=len(change),change=change.mean(),
                se_change=change.std(ddof=1)/np.sqrt(len(change)),bias=bias.mean(),
                se_bias=bias.std(ddof=1)/np.sqrt(len(bias))))
        for count in (128,512,2048):
            def positive(method):
                return contrast[method].reshape(-1,count).mean(1)>0.
            before=positive("raw")
            after=positive("first")
            up=int((after&~before).sum())
            down=int((~after&before).sum())
            changes.append(dict(case=case,paths=3*count,reps=len(after),raw=int(before.sum()),
                first=int(after.sum()),up=up,down=down,
                two_sided_p=binomtest(up,up+down).pvalue if up+down else 1.))
        for method in ("physical","raw","first"):
            a=y[method]
            # Each row uses its first complete, consecutive mother blocks. No sign filtering.
            for size in (384,1536,6144):
                for law,mothers in (("triple",size//3),("pair",size//2),("independent",size)):
                    reps=len(a)//mothers
                    if reps<2:continue
                    aa=a[:reps*mothers].reshape(reps,mothers,3)
                    if law=="triple":delta=.5*(aa[:,:,0]+aa[:,:,1])-aa[:,:,2]
                    elif law=="pair":delta=aa[:,:,0]-aa[:,:,2]
                    else:delta=aa[:,:size//2,0]-aa[:,size//2:,2]
                    u=delta.mean(1)/d
                    assert np.isfinite(u).all() and (u!=0.).all()
                    runs.append(dict(case=case,method=method,paths=size,law=law,mothers=mothers,
                        reps=reps,positive=int((u>0.).sum()),rate=(u>0.).mean(),b=u.mean(),sd=u.std(ddof=1)))
    save("witness_source_gap",gaps)
    save("witness_signs",runs)
    save("witness_changes",changes)


def information():
    """Fresh physical and training draws for the additional information witness."""
    rows=[]
    for i,(case,eps,lam,n) in enumerate(SCENARIOS):
        dst=ROOT/("witness_extra_"+case+".npz")
        if not dst.exists():
            seed=994000000+100000*i
            vals=[]
            for b in range(SOURCES//BLOCK):
                s=seed+b*1000
                x=mc.draw(BLOCK,s+30000,eps,lam,orders=(0,1,2))
                physical=np.stack([extra(sl.physics(BLOCK,s,eps,lam*j,bool(j))) for j in (1.,-1.,0.)],1)
                vals.append(np.stack([physical,*[extra(x[k]) for k in (0,1,2)]],1))
            np.savez_compressed(dst,scores=np.concatenate(vals))
        with np.load(dst,allow_pickle=False) as f:
            scores=f["scores"]
        assert scores.shape==(SOURCES,4,3) and np.isfinite(scores).all()
        d=(eps*lam)**2
        delta=(.5*(scores[:,:,0]+scores[:,:,1])-scores[:,:,2])/d
        for j,key in enumerate(("physical","raw","first","second")):
            u=delta[:,j];gap=u-delta[:,1]
            sd=scores[:,j,2].std(ddof=1)
            rows.append(dict(case=case,method=key,N=len(u),coefficient=u.mean(),
                se=u.std(ddof=1)/np.sqrt(len(u)),diff_raw=gap.mean(),se_diff_raw=gap.std(ddof=1)/np.sqrt(len(u)),
                null_sd=sd,standardized=u.mean()/sd,group_shift=np.sqrt(n)*d*u.mean()/sd))
        print("information",case,flush=True)
    save("witness_extra",rows)


def test():
    from calibrated_test import wilson
    rows=[]
    k=int(.05*(CAL+1))
    for i,(case,eps,lam,n) in enumerate(SCENARIOS):
        dst=ROOT/("witness_test_"+case+".npz")
        if not dst.exists():
            splits=[]
            assert CAL*n%BLOCK==0
            for split in range(3):
                bank=[]
                for j in range(CAL*n//BLOCK):
                    seed=991000000+i*1000000+100000*split+1000*j
                    raw=sl.physics(BLOCK,seed,eps,lam,split==2)
                    x=raw@sa.BASIS
                    ll=ss.projected(ss.components(x,eps),eps,lam)[0]
                    bank.append(np.column_stack([features(raw),ll]))
                splits.append(np.concatenate(bank))
            np.savez_compressed(dst,scores=np.array(splits),keys=KEYS+("llr",))
        with np.load(dst,allow_pickle=False) as f:
            data=f["scores"]
            assert data.shape==(3,CAL*n,len(KEYS)+1) and np.isfinite(data).all()
            for j,key in enumerate(f["keys"]):
                ref,off,on=data[:,:,j].reshape(3,CAL,n).sum(2)
                t=np.sort(ref)[-k]
                fp,l0,h0=wilson(off>t)
                p,l1,h1=wilson(on>t)
                a=np.sort(data[1,:,j]);b=data[2,:,j]
                auc=(a.searchsorted(b,"right")+a.searchsorted(b,"left")).mean()/(2*len(a))
                r=np.sort(off)
                gauc=(r.searchsorted(on,"right")+r.searchsorted(on,"left")).mean()/(2*len(r))
                rows.append(dict(case=case,n=n,records=CAL*n,groups=CAL,k=k,key=key,
                    false_positive=fp,low0=l0,high0=h0,power=p,low1=l1,high1=h1,
                    auc=auc,group_auc=gauc,threshold=t))
        print("test",case,flush=True)
    save("witness_test",rows)
    record("witness_run",dict(cal=CAL,k=k,marginal=k/(CAL+1),p_conditional_excess=binom.cdf(k-1,CAL,.05),
           test_histories=sum(n*CAL*3 for _,_,_,n in SCENARIOS), response_sources=SOURCES, weak_sources=SOURCES//2))


def audit():
    """Compare the marginal carrier block with its independent window-only implementation."""
    import window_metric as wm
    import sideband as sb
    errs={}
    for eps in (.015,.06):
        y=sa.draw(128,994700000+int(1e3*eps),eps,1.,view="raw")[:,0]
        f=wm.fetch(y,eps)
        O=f["rot"]
        for p in (1,5,12):
            sig=sb.expectations(y,f,eps,p,False)
            for shared in (0,1):
                m=sig[0][:,:-1,:4]+sig[0][:,1:,4:8]
                m[...,0]+=sig[1+shared]
                S=wm.diffusion(f,eps,shared,f["speed"])
                cov=sb.calculate(f,S,f["v"],eps,p,wm.R,False)
                left=O@cov[:,:,:4,:4]@wm.tr(O)
                right=O@cov[:,:,4:8,4:8]@wm.tr(O)
                up=O@cov[:,:,4:8,:4]@wm.tr(O)
                diag,w=wm.covariance(f,S,f["v"])
                for name,x in dict(mean=m-f["N" if shared else "M"],
                    diag=diag-left[:,:-1]-right[:,1:],offdiag=w-up[:,1:-1]).items():
                    errs[name]=max(errs.get(name,0),abs(x).max())
    assert max(errs.values())<1.e-10
    record("witness_audit",errs)
    print("window and sideband",errs)


if __name__=="__main__":
    import sys
    if len(sys.argv)==1 or "exact" in sys.argv:exact()
    if len(sys.argv)==1 or "response" in sys.argv:response()
    if len(sys.argv)==1 or "directions" in sys.argv:directions()
    if len(sys.argv)==1 or "information" in sys.argv:information()
    if len(sys.argv)==1 or "test" in sys.argv:test()
    if len(sys.argv)==1 or "audit" in sys.argv:audit()
