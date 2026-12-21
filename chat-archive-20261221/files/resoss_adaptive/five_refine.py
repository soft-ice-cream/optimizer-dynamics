"""Refine the quadrature when the learnt radial functions are sharp inside the annulus."""
from five_plan import *
def transition(model):
    a,b=model['radius'];p,q=model['mass']
    return (.5*(a+b),b-a,np.log((p/q)*np.sqrt(b/a)))
def calc(n,mesh):
    pool={k:[get(trainfile(0,0,u,k)) for u in range(REPS)] for k in ['rbf','grid','pair']}
    jumps=[transition(m)for m in pool['pair']]
    assert min(y for x,y,z in jumps)>.15
    out=[]
    # The sharp transition is unique for each two-point fit. Use the union of
    # the predicted transition regions and fewer regular panels in this branch.
    for branch in (0,1):
        centers=jumps if branch else ()
        geo=fr.grid(n,mesh=None if branch else mesh,centers=centers)
        assert abs(geo[2].sum()-1)<1.e-7
        for k in (['pair']if branch else ['rbf','grid']):
            for u,model in enumerate(pool[k]):
                f=coef(*geo[:2],k,model)
                out.append(dict(prior='base',order=n,mesh=mesh,rep=u,method=k,cells=len(geo[2]),**fr.measures(f,geo)))
            print(n,k,len(geo[2]),np.mean([r['signed'] for r in out if r['method']==k]),flush=True)
    return out
def report():
    old=table('five_integral')
    new=table('five_refine')
    summary=[]
    for key in ('rbf','grid','pair'):
        def getvec(tab,q):return np.array([float(r['signed'])for r in tab if r['order']==str(q)
                                           and r['method']==key and r['prior']=='base'])
        x,y,z=getvec(old,18),getvec(new,12),getvec(new,16)
        assert x.shape==y.shape==z.shape==(REPS,)
        summary.append(dict(method=key,refined=z.mean(),lo=z.min(),hi=z.max(),
                          worst=abs(y-z).max(),initial=abs(x-z).max(),old=x.mean()))
    print(summary)
    save('five_refine_means',summary)
if __name__=='__main__':
    a=calc(12,.044);save('five_refine_12',a)
    b=calc(16,.030)
    save('five_refine',a+b);report()
