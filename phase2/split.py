"""Verify the two half-batch prediction using actual discrete updates. See SPLIT_PLAN.md."""
from itertools import combinations, product
import numpy as np
from phase2.audit import save
from phase2.edges import response


def kernel_check():
    # L_h[L_r(X-D)+(1+alpha)D] = L_h L_r(X)+alpha L_r(D), zero initial filters.
    rng = np.random.default_rng(73581)
    worst = 0.
    for r,h in ((.3,.01),(.003,1.e-6),(.71,.49)):
        alpha = h*(1-r)/(r-h)
        x = y = z = left = outer = 0.
        for g1, g2 in rng.normal(size=(10000,2)):
            X = ((g1+g2)/2)**2
            D = ((g1-g2)/2)**2
            x = (1-r)*x+r*(X-D)
            y = (1-r)*y+r*X
            z = (1-r)*z+r*D
            left = (1-h)*left+h*(x+(1+alpha)*D)
            outer = (1-h)*outer+h*y
            worst = max(worst,abs(left-outer-alpha*z))
            assert left >= -1.e-12
    print("kernel maximum error",worst)
    assert worst < 1.e-10


def finite_pool():
    data = np.array([-3.,-1.,0.,2.,5.,9.])
    ids = list(range(len(data)))
    pairs = [(data[list(a)].mean(),data[list(b)].mean())
             for a in combinations(ids,2)
             for b in combinations([j for j in ids if j not in a],2)]
    g1,g2=np.array(pairs).T
    X = ((g1+g2)/2)**2
    D = ((g1-g2)/2)**2
    est = X-(1-4/len(data))*D
    print("without replacement",len(pairs),(g1*g2).mean(),X.mean(),est.mean())
    assert abs(est.mean()-data.mean()**2)<1.e-12


def verify():
    angle = np.pi/8
    U = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    freq = np.sqrt([1.,2.])
    e = np.array([.2,1.])
    v = np.array([.01,9.])
    s = 1/(np.sqrt(v)+1)
    K = (U*freq**2)@U.T
    F = .4*np.ones((2,2))+.01*np.eye(2)
    probs = [.01,.99]
    Ks = [F/probs[0],(K-F)/probs[1]]
    inv = 1/np.sqrt(s)
    H = K*inv[:,None]*inv
    Hs = [m*inv[:,None]*inv for m in Ks]
    phi = np.arange(32)*2*np.pi/32
    phase = np.stack(np.meshgrid(phi,phi,indexing="ij"),axis=-1)
    q = (np.sqrt(2*e)*np.cos(phase)/freq@U.T)*np.sqrt(s)
    p = (-np.sqrt(2*e)*np.sin(phase)@U.T)/np.sqrt(s)
    pairs = []
    for i,j in product(range(2),repeat=2):
        g1,g2 = q@Hs[i],q@Hs[j]
        g = (g1+g2)/2
        diff = ((g1-g2)/2)**2
        pairs.append((probs[i]*probs[j],g,diff))
    mean_sq = sum(w*g*g for w,g,d in pairs)
    cross = sum(w*(g*g-d) for w,g,d in pairs)
    assert np.max(abs(cross-(q@H)**2))<1.e-11
    z_all = response(mean_sq, freq, 3.)
    z_cross = response(cross, freq, 3.)
    def after(pn,vn,h,delta):
        assert np.min(vn)>0
        t = np.sqrt(1/(np.sqrt(vn)+1))
        qn = (1-h)*q+delta*t*t*pn
        eig,B = np.linalg.eigh(t[..., :,None]*H*t[...,None,:])
        Q = np.einsum("...ij,...i->...j",B,qn/t)
        P = np.einsum("...ij,...i->...j",B,pn*t)
        return (eig*Q**2+P**2)/2
    expected = np.array([[.06146664,.02636161],[-.04920971,-.08419418],[-.04920971,-.08419418]])
    rows = []
    for delta in (.001,.0001,.00001):
        h = delta**2
        r = 3*delta
        alpha = h*(1-r)/(r-h)
        effect = np.zeros((3,2))
        for w,g,d in pairs:
            pn = (1-h)*p-delta*g
            z1 = (1-r)*z_all+r*g*g
            z2 = (1-r)*z_cross+r*(g*g-d)
            ref = after(pn,(1-h)*v+h*g*g,h,delta)
            for i,source in enumerate((z1,z2+d,z2+(1+alpha)*d)):
                result = after(pn,(1-h)*v+h*source,h,delta)
                effect[i] += w*(result-ref).mean((0,1))/h
        print("split",delta,effect)
        for i,name in enumerate(("all","cross","positive")):
            rows.append(dict(delta=delta,method=name,low=effect[i,0],high=effect[i,1],
                             pred_low=expected[i,0],pred_high=expected[i,1]))
    assert np.max(abs(effect-expected)) < .005
    return rows


if __name__ == "__main__":
    kernel_check()
    finite_pool()
    save("split",verify())
