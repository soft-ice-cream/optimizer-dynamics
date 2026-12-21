"""Check the 11-probe features and higher order interpolation independently.

Recompute response matrices for a few fixed data records. Use the barycentric
formula with binomial weights on equispaced grids, and not-a-knot B-splines.
No model-fitting or decision parameters are selected here.
"""
from common import np, ROOT, save
from gateaudit_curve import packed, reconstruct, DESIGN, CUBES, LOWER
from gateaudit_density import resolution
from gateaudit_prices import block, EXAM
from gateaudit_mix import gate, protect
from scipy.special import logsumexp
from scipy.interpolate import make_interp_spline
from math import comb
from itertools import permutations


def coefficients(m,width):
    z = np.clip(np.arange(-160,161),-80,80)
    grid = np.linspace(-80.,80.,m)
    if width=='spline':
        assert m==21
        return make_interp_spline(grid,np.eye(m),k=3)(z)
    frac = (z+80.)*(m-1)/160.
    result = np.zeros((len(z),m))
    for i,q in enumerate(frac):
        x = int(q)
        if q==x:
            result[i,x] = 1.
            continue
        half = min(width//2,(m-1)//2,max(2,min(x+1,m-1-x)))
        count = 2*half
        first = min(m-count,max(0,x+1-half))
        ids = first+np.arange(count)
        prior = np.array([(-1)**j*comb(count-1,j)for j in range(count)],float)
        w = prior/(q-ids)
        result[i,ids] = w/w.sum()
    assert np.max(abs(result.sum(1)-1.))<1.e-12
    assert np.max(abs(result@grid-z))<1.e-11
    return result


def unpack(v):
    w = np.zeros((4,4))
    w[LOWER] = v[8:18]
    t = np.empty((4,4,4))
    for index,abc in enumerate(CUBES):
        for i,j,k in set(permutations(abc)):
            t[i,j,k] = v[18+index]
    return w,t


def probe(f):
    assert f.shape==(11,38)
    amp = np.sqrt(2.*np.sum(f[:,:4].reshape(11,2,2)**2,axis=2)).max()
    h = np.array([(unpack(row)[1]**2).sum()/6. for row in f])
    b = (f[:,4:8]**2).sum(1)
    odd = np.arange(1,11,2)
    p = np.exp(-.5*((odd-5)*.9)**2)
    p /= p.sum()
    values = []
    for j in odd:
        first = min(2,max(0,j//2-1))
        ids = 2*(first+np.arange(4))
        x = ids-j
        # Recover a local cubic from function values at the even nodes.
        v = f[j]-np.linalg.solve(np.vander(x,increasing=True),f[ids])[0]
        W,T = unpack(f[j])
        D,U = unpack(v)
        diag = np.diag_indices(4)
        W[diag] = np.exp(W[diag])
        D[diag] *= W[diag]
        a0 = np.linalg.norm(v[4:8])**2
        a1 = np.linalg.norm(W@v[:4])**2
        a2 = np.linalg.norm(np.linalg.solve(W.T,D.T))**2
        a3 = (U**2).sum()/(6.+(T**2).sum())
        values.append([a0,a1,a2,a3,a0+a1+a2+a3])
    v = np.asarray(values)
    return np.r_[np.sqrt(p@v),np.sqrt(v[:,-1].max()),p@h[odd],h[odd].max(),
                 amp,min(amp,8.),h.max(),b.max(),abs(np.diff(np.log1p(h))).max(),
                 abs(np.diff(np.log1p(b))).max(),h[5],b[5]]


def check(k,mesh,prob):
    # Three fixed diagnostics. No data-driven adjustment is made after scoring.
    d = DESIGN[k]
    a = block(k,0)
    ids = np.unique([0,1,np.argmax(a['C'][:,8])])
    with np.load(ROOT/'gatetrans_data'/f'probe_{k}_00.npz',allow_pickle=False) as u:
        y = u['Y'][512+ids]
    x = a['X'][ids]
    z,t = x[:,12:16:2]+1j*x[:,13:16:2],x[:,16:18]
    phi = mesh*(np.sqrt(d.tau)*d.nu)
    centers = packed(d,z,t,phi[80:241],False)
    priors = gate(x)
    obs = np.stack([probe(f[::16])for f in centers])
    curvature = np.max(abs(obs-a['C'][ids])/(1.+abs(obs)))
    records = []
    for m in (11,21,41,81,161):
        values = centers[:,::160//(m-1)]
        for width in ([4,8,12,16,'spline'] if m==21 else [4,12]):
            w = coefficients(m,width)
            labels = np.stack([reconstruct(d,w@f,y[i],phi,prob,False)for i,f in enumerate(values)])
            scores = protect(logsumexp(labels,b=priors,axis=1)[:,None],y)[:,0]
            if width in (4,12):
                idx = (11,21,41,81,161).index(m)
                expected = a['old' if width==4 else 'error'][ids,idx]
            else:
                expected = a['alt'][ids,(4,8,16,'spline').index(width)]
            err = np.max(abs(scores-a['ref'][ids]-expected))
            records.append(dict(group=k,n=len(ids),m=m,width=width,probe=curvature,score=err,
                                norm=abs(w).sum(1).max(),minimum=w.min()))
            assert max(curvature,err)<1.e-7,(k,curvature,err)
    return records


def main():
    grid,prob = resolution(320)
    rows = []
    for k in EXAM:
        r = check(k,grid,prob)
        rows.extend(r)
        print(k,'probe',r[0]['probe'],'score',max(v['score']for v in r),flush=True)
    save('gateaudit_high',rows)


if __name__=='__main__':
    main()
