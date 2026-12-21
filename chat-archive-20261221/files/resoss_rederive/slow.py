"""Exploratory limit at fixed slow horizon and increasing period count. No fitting."""
from validate import *
def make(n):
    p=gen.setup(n,69031)
    z0=np.array([[1.+0j,.95*np.exp(.8j)]])
    p=expose(p,np.tile(z0,(n,1)))
    p['shared'][:]=np.arange(n)<n//2
    for key,val in dict(clock=.70,kappa=.65,force=[.45,.55],delta=.32,
                        gamma=[.12,.16],sigma=[.13,.14],nonlinear=True).items():p[key][:]=val
    return p
def test():
    n=3072
    p=make(n)
    c=np.array([coefficient(p,init(p),np.tile(q,(n,1))) for q in np.eye(6)])
    d=(abs(c)**2).sum((0,2))
    rows=[]
    for h in [4,16,64,128]:
        for t in [.48,.12,.03,.0075]:
            seed=992851+h
            e=t/h;grid=(h,)
            z=true_path(p,seed,e,grid)
            s,_,a,_,_,fake=old_shift(p,seed,e,grid,practical=True,extras=True)
            def measure(x):return F(x,p['sigma'][:,None,:])+s
            r=measure(z);q=measure(fake)
            for shared in (True,False):
                m=p['shared']==shared
                def var(x):return (x[m].var(0,ddof=1)).sum()
                cp=d[m][0]*t**3/3
                out=dict(h=h,T=t,eps=e,shared=int(shared),start_constant=d[m][0]/3,
                         old=var(r),new=var(r-a),old_q=var(q),new_q=var(q-a),
                         old_q_over_leading=var(q)/cp,old_over_leading=var(r)/cp,
                         ratio=var(r-a)/var(r),ratio_q=var(q-a)/var(q),
                         terminal_error=(abs((r-q)[m])**2).sum((1,2)).mean())
                rows.append(out)
            print(h,t,round(rows[-1]['old_q_over_leading'],4),round(rows[-1]['ratio'],5),flush=True)
            save('slow',rows)
if __name__=='__main__':test()
