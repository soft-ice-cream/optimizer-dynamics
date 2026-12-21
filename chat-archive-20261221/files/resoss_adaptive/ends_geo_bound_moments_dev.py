"""Exhaustive finite-state validation and physical development of moment bounds."""
from itertools import product
from common import np,save,time
from period_core import draws
from ends_geo_dev import DESIGN
from ends_geo_study import predict
import ends_geo_bound as bound
import ends_geo_bound_moments as moments

def exact():
    rows=[]
    n=13
    p=np.array([.29,.71]);q=np.array([.77,.23]);r=np.array([-.97,.83])
    ids=np.array(list(product(range(2),repeat=n)))
    prob=p[ids[:,0]]*np.prod(q[ids[:,1:]],axis=1)
    b=dict(logw=np.log((p/q)[ids]),label=r[ids],M=np.ones(len(ids)))
    for arms,t in [(2,1),(2,2),(2,3),(2,6),(3,2),(4,1),(4,3),(6,1),(6,2)]:
        size=(n-1)//(arms*t)
        P=np.zeros((2,2))
        for a in range(2):
            for rest in product(range(2),repeat=size):
                seq=np.array((a,*rest))
                w=(p/q)[seq];u=np.prod(q[seq[1:]])
                for j in range(2):P[a,j]+=u*w[seq==j].sum()/w.sum()
        assert np.max(abs(p@P-p))<1.e-12
        mu=np.linalg.matrix_power(P,t)@r
        m=moments.moments(b,arms,t,strides=(1,2,3))
        target=np.array([p@(mu**j)for j in range(1,min(arms,6)+1)])
        error=np.max(abs(prob@m-target))
        f=np.full(len(prob),.2)
        base=prob@bound.reward(f,m[:,0])
        q_bound=base+prob@moments.quadratic(m,f)
        p_bound=prob@moments.polynomial(m)
        truth=bound.gain(np.array(p@r))
        jensen=p@bound.gain(mu)
        if error>1.e-11 or not (base<=truth+1.e-12 and truth<=jensen+1.e-12
                               and min(q_bound,p_bound)>=jensen-1.e-12):
            raise ArithmeticError((arms,t,error,truth,q_bound,p_bound))
        rows.append(dict(arms=arms,steps=t,size=size,error=error,truth=truth,
                         jensen=jensen,quadratic=q_bound,polynomial=p_bound))
    save('ends_geo_bound_moments_check',rows)
    worst=0.
    x=np.linspace(-1.,1.,1001)
    v=np.column_stack([x**j for j in range(1,7)])
    for a in np.linspace(-4.,4.,401):
        f=np.full_like(x,a)
        loss=bound.gain(x)-bound.reward(f,x)
        worst=max(worst,(loss-moments.quadratic(v,f)).max())
    assert worst<1.e-10
    print('moments',max(z['error']for z in rows),'majorant',worst,flush=True)

def run():
    exact()
    rows=[]
    for i in (9,6,3,0,15,12):
        m,K,c=DESIGN[i];tau=c/K
        start=time.perf_counter()
        for u in range(8):
            seed=3008000000+10000*i+100*u
            d=draws(128,K,m,seed)
            b=bound.bank(d,m,tau,seed+1,count=49,pool=4 if i in (9,15)else 12,
                         guide='nonlinear'if i in (9,12,15)else'center')
            f=predict('implicit'if i==0 else'local',b['y'],m,tau)
            for g in (2,6):
                for t in ((1,2,3,4,6,8,12)if g==2 else(1,2,4)):
                    a=moments.scores(b,f,g,t,strides=(1,3,5))
                    v={k:float(w.mean())for k,w in a.items()}
                    rows.append(dict(i=i,m=m,K=K,c=c,u=u,seed=seed,g=g,steps=t,**v))
        save('ends_geo_bound_moments_dev',rows)
        group=[x for x in rows if x['i']==i]
        avg=lambda key:np.mean([x[key]for x in group])
        desc=[]
        for g,t in dict.fromkeys((x['g'],x['steps'])for x in group):
            key='quadratic'if g==2 else 'polynomial'
            d=np.array([x[key]for x in group if x['g']==g and x['steps']==t])
            desc.append(f"{g}x{t} {d.mean():.3g}/{d.std(ddof=1)/np.sqrt(len(d)):.2g}")
        print(i,round(time.perf_counter()-start,1),avg('lower'),avg('naive'),*desc,flush=True)
if __name__=='__main__':run()
