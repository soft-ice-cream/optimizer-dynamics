"""Counterexamples and independent recomputation of the projected stiffness checks."""
import numpy as np
from phase2.audit import read, save


def response(data, omega, kappa):
    # Periodic data are samples on one or two phase circles, not a training trajectory.
    shape = data.shape[:-1]
    grids = [np.fft.fftfreq(n, 1/n) for n in shape]
    freq = sum(x*y for x,y in zip(omega,np.meshgrid(*grids,indexing="ij"),strict=True))
    axes = tuple(range(len(shape)))
    raw = np.fft.fftn(data,axes=axes)
    return np.fft.ifftn(raw*(kappa/(kappa+1j*freq))[...,None],axes=axes).real


def resonance():
    # Same 1:3 oscillator used in MODES.md. Keep a single time phase.
    t = np.arange(96)*2*np.pi/96
    vals = []
    for psi in (np.pi/2, -np.pi/2):
        u = np.cos(t)
        v = np.cos(3*t+psi)
        x = np.sin(t)
        y = 3*np.sin(3*t+psi)
        p = np.stack((u-v,np.sqrt(2)*(u+v)),axis=-1)
        force = np.stack((x-y,np.sqrt(2)*(x+y)),axis=-1)
        z = response(force**2,[1.],100)
        vals.append(.5*np.mean(p*p*(z-force**2),axis=0)@np.array([-1/8,-1/96]))
    print("1:3 change from base",vals)
    assert vals[0] > 0 and vals[1] < 0


def variable_H():
    # Two equiprobable SPD Hessians. At the test state eta=2, eps=1, S=I.
    phi = 2*np.pi*np.arange(32)/32
    phases = np.stack(np.meshgrid(phi,phi,indexing="ij"),axis=-1)
    w = np.sqrt([1.,2.])
    u = np.array([[np.cos(.02),-np.sin(.02)],[np.sin(.02),np.cos(.02)]])
    H = (u*w**2)@u.T
    diff = u@np.array([[.5,.5],[.5,0.]])@u.T
    assert np.linalg.eigvalsh(H-diff).min() > 0 and np.linalg.eigvalsh(H+diff).min() > 0
    amp = np.sqrt([.002,2.])
    q = (np.cos(phases)*amp/w)@u.T
    p = (-np.sin(phases)*amp)@u.T
    def evaluate(batches):
        power = sum((q@k)**2 for k in batches)/len(batches)
        dv = response(power,w,1.)-power
        assert abs(dv.mean(axis=(0,1))).max()<1.e-12
        def low(t):
            s = np.sqrt(2/(np.sqrt(1.+t*dv)+1))
            eig,U = np.linalg.eigh(s[...,None,:]*H*s[..., :,None])
            Q = np.sum((q/s)*U[...,0],axis=-1)
            P = np.sum((p*s)*U[...,0],axis=-1)
            return .5*(eig[...,0]*Q**2+P**2)
        h = .0001
        return np.mean(low(h)-low(-h))/(2*h)
    constant = evaluate([H])
    changing = evaluate([H-diff,H+diff])
    print("low-mode cost of switching Hessians",constant,changing)
    assert constant < 0 < changing and abs(changing-3.37493e-7)<1.e-11


def random_stiffness():
    """All sample curvatures SPD, yet both modal drifts can get worse."""
    theta = np.pi/8
    U = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    w = np.array([1.,np.sqrt(2.)])
    e = np.array([.2,1.])
    v = np.array([.01,9.])
    s = 1/(np.sqrt(v)+1)
    K = (U*w**2)@U.T
    F = .4*np.ones((2,2))+.01*np.eye(2)
    probs = [.01,.99]
    Ks = [F/probs[0],(K-F)/probs[1]]
    inv = 1/np.sqrt(s)
    H = K*inv[:,None]*inv
    Hs = [m*inv[:,None]*inv for m in Ks]
    assert min(np.linalg.eigvalsh(k).min() for k in Hs)>0
    assert np.allclose(sum(p*m for p,m in zip(probs,Hs)),H)
    A = np.zeros((2,2))
    for prob,k in zip(probs,Ks):
        X = U*(k@U)
        A += prob*((X.T/(4*np.sqrt(v)))@X)
    assert A[0,1] < 0 and np.linalg.eigvalsh(A)[0] > 0
    phi = np.arange(32)*2*np.pi/32
    phase = np.stack(np.meshgrid(phi,phi,indexing="ij"),axis=-1)
    q = (np.sqrt(2*e)*np.cos(phase)/w@U.T)*np.sqrt(s)
    p = (-np.sqrt(2*e)*np.sin(phase)@U.T)/np.sqrt(s)
    gs = [q@matrix for matrix in Hs]
    second = sum(weight*g*g for weight,g in zip(probs,gs))
    kappa = 3.
    z = response(second,w,kappa)
    x = kappa**2
    den = (x+(w[0]-w[1])**2)*(x+(w[0]+w[1])**2)
    pred = (-2*np.diag(A)*e**2/(x+4*w*w)
            -4*A[0,1]*e.prod()*(x+w[::-1]**2-w**2)/den)
    def energy(q,p,v):
        t = np.sqrt(1/(np.sqrt(v)+1))
        eig,B = np.linalg.eigh(t[..., :,None]*H*t[...,None,:])
        Q = np.einsum("...ij,...i->...j",B,q/t)
        P = np.einsum("...ij,...i->...j",B,p*t)
        return (eig*Q**2+P**2)/2
    def Fv(scale):
        return energy(q,p,v+scale*(z-second)).mean((0,1))
    # Fourth-order numerical derivative with the physical state held fixed.
    r = 1.e-6
    empirical = (Fv(-2*r)-8*Fv(-r)+8*Fv(r)-Fv(2*r))/(12*r)
    print("random stiffness",A,"prediction",pred,"independent",empirical)
    assert np.all(pred>0) and max(abs(empirical-pred)) < 2.e-6
    for delta in (.001,.0001,.00001):
        h = delta**2
        r = kappa*delta
        rate = 1/(1/h-1/r+1)
        diff = np.zeros(2)
        for weight,g in zip(probs,gs):
            pn = (1-h)*p-delta*g
            def energy_after(vn):
                return energy((1-h)*q+delta*pn/(np.sqrt(vn)+1),pn,vn)
            base = energy_after((1-h)*v+h*g**2)
            filtered = energy_after((1-rate)*v+rate*((1-r)*z+r*g**2))
            diff += weight*((filtered-base).mean((0,1))/h)
        print("random stiffness discrete change",delta,diff)
        if delta==.00001:
            assert max(abs(diff-pred))<.003


def stiffness():
    rows=[]
    for seed in (6601,6602):
        data=read("ritz",seed)
        for arm, obj in data["results"].items():
            P=np.asarray(obj["projected"])
            g=np.asarray(obj["gram"])
            w,u=np.linalg.eigh((P+P.T)/2)
            assert np.allclose(w,obj["eigenvalues"],rtol=1.e-7,atol=1.e-11)
            perp=g-P.T@P
            assert min(np.linalg.eigvalsh(perp)) >= -1.e-9*np.trace(g)
            rel=np.sqrt(np.maximum(0.,np.diag(u.T@perp@u))/np.diag(u.T@g@u))
            total=np.sqrt(np.trace(perp)/np.trace(g))
            assert np.allclose(rel,obj["leakage"],rtol=1.e-6,atol=1.e-9)
            assert abs(total-obj["total"]) < 1.e-8
            nu=obj["nu"]
            assert abs(nu-.1/(1-.9**33))<1.e-12
            beta=1-nu
            cos=(1+beta-nu*w)/(2*np.sqrt(beta))
            each=np.abs(cos)<1
            eigval, basis = np.linalg.eigh(g)
            assert min(eigval)>0 and max(eigval)/min(eigval)<1.e8
            inv = basis/np.sqrt(eigval)
            min_leak = np.sqrt(max(0.,np.linalg.eigvalsh(inv.T@perp@inv)[0]))
            assert min_leak<=min(rel)+1e-10
            print(seed,arm,"eigenvalues",w,"off",rel,"pooled",total,"oscillatory",each)
            for j in range(4):
                cycles=np.arccos(np.clip(cos[j],-1.,1.))/(2*np.pi*(-np.log(beta))) if each[j] else 0.
                rows.append(dict(seed=seed,arm=arm,mode=j,eigenvalue=w[j],leak=rel[j],
                                 total=total,min_leak_all=min_leak,skew=obj["skew"],complex_pair=int(each[j]),
                                 cycles_per_energy_efold=cycles))
    save("stiffness",rows)


if __name__ == "__main__":
    resonance()
    variable_H()
    random_stiffness()
    stiffness()
