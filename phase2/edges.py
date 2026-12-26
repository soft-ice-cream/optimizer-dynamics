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
            print(seed,arm,"eigenvalues",w,"off",rel,"pooled",total,"oscillatory",each)
            for j in range(4):
                cycles=np.arccos(np.clip(cos[j],-1.,1.))/(2*np.pi*(-np.log(beta))) if each[j] else 0.
                rows.append(dict(seed=seed,arm=arm,mode=j,eigenvalue=w[j],leak=rel[j],
                                 total=total,skew=obj["skew"],complex_pair=int(each[j]),
                                 cycles_per_energy_efold=cycles))
    save("stiffness",rows)


if __name__ == "__main__":
    resonance()
    variable_H()
    stiffness()
