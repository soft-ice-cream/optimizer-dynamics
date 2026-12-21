"""Scalar Gaussian check of one-branch and paired label error rates.

A moment-difference Hermite expansion avoids catastrophic subtraction of
two inexact double-precision posteriors when the true error is tiny.
"""
from common import np,save
from scipy.special import roots_legendre
from gramaudit_orbit import uniform
from slowpair_netgrid import sphere,tetra

KEY=3180977550
COUNT=4096
ORDERS=tuple(range(3,9))
B=tuple(.4/(2.**i)for i in range(6))


def sets(t,rng):
    for k in ORDERS:
        x,w=uniform(t,k)
        yield 'jacobi'+str(k),k-1,x,w
    q=sphere(t,rng)
    yield 'sphere',3,np.column_stack([q,-q]),np.full((len(t),6),1./6.)
    q=tetra(t,rng)
    yield 'tetra',2,q,np.full((len(t),4),.25)


def calc(name,p,t,z,nodes,prob):
    N=len(t)
    order=44
    err=np.zeros((order+2,N))
    for j in range(order+2):
        err[j]=np.sum(nodes**j*prob,axis=1)-(1.-j%2)/(1.+j)
    assert np.max(abs(err[:p+1]))<2.e-13
    err[:p+1]=0.
    q,w=roots_legendre(48)
    q=q[None,:]
    w=w[None,:]*.5
    a=[1.,z]
    for j in range(2,p+2):a.append((z*a[-1]-a[-2])/j)
    J=lambda y:1.+.25*y
    lead=a[p]*err[p+1]
    pairlead=lead*J(z) if p%2 else (err[p+2]*a[p+1]*J(z)+t*err[p+1]*(a[p-1]*J(z)+.25*a[p]))
    power=p-1+(1-p%2)
    rms=lambda x:np.sqrt(np.mean(x*x))
    rows=[]
    for b in B:
        pair=[]
        raw=[]
        direct=0.
        for u in (b,-b):
            y=z+u*t
            def evidence(x,w):
                q=w*np.exp(x*(u*y[:,None]-.5*u*u*x))
                den=q.sum(1)
                mu=np.sum(q*x,axis=1)/den
                return mu,den
            exact=evidence(q,w)[0]
            estimate,den=evidence(nodes,prob)
            # Delta numerator minus full posterior times delta denominator.
            a0=np.ones_like(t)
            a1=y
            value=np.zeros_like(t)
            for j in range(2,order+1):
                aj=(y*a1-a0)/j
                value+=u**j*aj*(err[j+1]-exact*err[j])
                a0,a1=a1,aj
            diff=value/den
            direct=max(direct,np.max(abs(estimate-exact-diff)))
            raw.append(diff)
            pair.append(J(y)*diff/u)
        gap=.5*(pair[0]+pair[1])
        assert direct<1.e-12,direct
        rows.append(dict(name=name,n=N,p=p,pair_power=power,b=b,seed=KEY,one=rms(raw[0]),
                         pair=rms(gap),one_const=rms(lead),pair_const=rms(pairlead),
                         one_remainder=rms(raw[0]/b**p-lead),
                         pair_remainder=rms(gap/b**power-pairlead),
                         direct=direct))
    return rows


def main():
    rng=np.random.default_rng(KEY)
    t=rng.uniform(-1.,1.,COUNT)
    z=rng.normal(size=COUNT)
    allrows=[]
    fits=[]
    for name,p,nodes,prob in sets(t,rng):
        rows=calc(name,p,t,z,nodes,prob)
        z1=lambda field:np.array([r[field]for r in rows])
        slope=lambda field:np.polyfit(np.log(z1('b')[-4:]),np.log(z1(field)[-4:]),1)[0]
        r=rows[-1]
        row=dict(name=name,p=p,pair_power=r['pair_power'],N=COUNT,seed=KEY,
                 direct=max(z1('direct')),one=slope('one'),pair=slope('pair'),
                 one_remainder=slope('one_remainder'),pair_remainder=slope('pair_remainder'),
                 one_const=r['one_const'],pair_const=r['pair_const'])
        assert abs(row['one']-p)<.02 and abs(row['pair']-r['pair_power'])<.02
        print(name,*(round(row[k],5)for k in ('one','pair','one_remainder','pair_remainder')))
        allrows+=rows
        fits.append(row)
    save('gramaudit_orbit_rate',allrows)
    save('gramaudit_orbit_rate_summary',fits)


if __name__=='__main__':main()
