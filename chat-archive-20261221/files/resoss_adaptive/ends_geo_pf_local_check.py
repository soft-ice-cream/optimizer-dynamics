"""Check common-center cancellation and physical endpoint replay."""
from common import np,save
from itertools import product
from period_core import draws
import ends_geo_pf_local as loc
import ends_geo_pf_smooth as sm

def atoms():
    # h is a discrete static row. u is a path coordinate. The center is
    # sampled from the two proposal conditionals given a retained state.
    q=np.array([.37,.63])
    p=np.array([.29,.71])
    a=np.array([.4,2.3])
    b=np.array([[.65,2.1],[.93,.35]])
    r=np.array([[-.95,.42],[.71,-.33]])
    mass=q[:,None]*p[None,:]*a[:,None]*b
    target=mass/mass.sum();rho=(target*r).sum()
    rows=[]
    for v,t in ((.0,.0),(.5,.4),(.97,.23),(1.,1.)):
        K=(1.-v)*q+v*np.eye(2)
        L=(1.-t)*p+t*np.eye(2)
        # Two h rows per particle, two total particles. For particle
        # zero, the first h row is the true one. For particle one,
        # condition on both rows and explicitly sum the choice.
        z=np.zeros(4)
        for h,u,c,d,g,i,j,y,k in product(range(2),repeat=9):
            e=(i,j)[k]
            wt=target[h,u]*K[h,c]*L[u,d]*K[c,g]*K[c,i]*K[c,j]*L[d,y]*a[e]/(a[i]+a[j])
            w=(a[h]+a[g])*b[h,u];w1=(a[i]+a[j])*b[e,y]
            post=(w*r[h,u]+w1*r[e,y])/(w+w1)
            z+=wt*np.array([1.,post,post*post,post*r[h,u]])
        err=max(abs(z[0]-1.),abs(z[1]-rho),abs(z[2]-z[3]))
        assert err<1.e-12
        rows.append(dict(static=v,path=t,error=err))
    return rows

def check():
    rows=[]
    save('ends_geo_pf_local_atoms',atoms())
    for j,(K,c) in enumerate(((12,.03),(12,1.),(12,8.64),(48,1.))):
        for m in (1,2,3):
            seed=3008580000+1000*j+10*m
            d=draws(8,K,m,seed,c/K)
            a=sm.bank(d,m,c/K,seed+1,sweeps=2)
            b=loc.bank(d,m,c/K,seed+1,count=3,pool=4,static=1.,initial=1.,path=1.)
            state=sm.chart.prepare(a['y'],m,c/K)
            h=sm.chart.static(d)
            z=loc._invstatic(h,state['hist'],np.random.default_rng(seed+2))
            h0=loc._forward(z,state['hist'])
            S=np.max(abs(h-h0))
            E=np.max(abs(a['label'][:,None]-b['signs']))
            W=np.max(abs(b['logw']-b['logw'][:,0,None]))
            assert max(E,S,W)<1.e-7
            rows.append(dict(seed=seed,m=m,K=K,c=c,static=S,sign=E,weight=W))
    save('ends_geo_pf_local_check',rows)
    print({k:max(t[k]for t in rows)for k in ('static','sign','weight')})
if __name__=='__main__':check()
