"""Cross-check the fitted boundary with a different eigenproblem and Krylov start."""
from boundary import *
def check(obj,eta,steps=36):
    b=.9
    v=obj.v
    D=obj.ell*((1-b)/eta)-(1-b)/(1+b)*(v[:,None]*v)+(b/(1-b*b))*(v[:,None]-v)**2
    assert (D>0).all()
    z=D.rsqrt()
    def act(x):
        # D^(-1/2) E[Delta X Delta] D^(-1/2), without L rescaling.
        x=x*z
        h=(obj.f@x).view(obj.n,obj.c,obj.p)@obj.q.transpose(1,2)
        r=obj.f.T@(h@obj.q).flatten(0,1)
        return ((r+r.T)*(.5/obj.n)-v[:,None]*x*v)*(z/obj.b)
    x=torch.diag(v/v.norm())
    diag=[];off=[]
    prev=0.
    for t in range(steps):
        y=act(x)
        if t:y-=off[-1]*prev
        a=proj(y,x)
        y-=a*x
        norm=y.norm()
        prev,x=x,y/norm
        diag.append(a);off.append(norm)
    a=torch.stack(diag).double().cpu().numpy()
    d=torch.stack(off).double().cpu().numpy()
    k=np.diag(a)+np.diag(d[:-1],1)+np.diag(d[:-1],-1)
    lam,w=np.linalg.eigh(k)
    return lam[-1],abs(w[-1,-1]*d[-1])
def run():
    rows=[]
    for j in range(36):
        with (OUT/f'b_{j}.csv').open(encoding='utf8') as f:a=next(csv.DictReader(f))
        key='_'.join(a[k] for k in ('task','r','t'))
        l,q,_=features(key)
        obj=Model(l,q,dtype=torch.float32 if j<12 else torch.float64)
        crit=float(a['full'])
        est,res=check(obj,crit)
        rows.append(dict(j=j,gain=est,krylov_residual=res))
        if j%6==5:print(j,'max gain difference',max(abs(r['gain']-1)for r in rows),flush=True)
    save(OUT/'check_boundary.csv',rows)
if __name__=='__main__':run()
