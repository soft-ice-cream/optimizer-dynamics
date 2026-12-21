"""Penalized convex calibration by damped Newton with held-fixed grouped grids."""
from common import *
from duo_plan import AMP,read_data,dev_high,DEV
from duo_moments import grid,poly
import duo_challenger_linear as lin
import duo_challenger_base as base
import duo_net as joint
from scipy.linalg import solve
def orders(y,scale=1.):
    grade=np.maximum(np.max(abs(y['s']),axis=(1,2))*AMP,np.max(np.linalg.eigvalsh(y['h']),axis=(1,2))*AMP**2)
    target=4.*np.ceil((6.+3.7*np.sqrt(grade))/4.)
    return np.ceil(scale*np.maximum(16.,target)).astype(int)
def blocks(y,scale):
    grade=orders(y,scale)
    for r in np.unique(grade):
        ids=np.flatnonzero(grade==r)
        lim=max(1,int(240000//(r*r)))
        for j in range(0,len(ids),lim):yield int(r),ids[j:j+lim]
def plan(d,n,detail=1):
    y=base.pick(d['y'],slice(n))
    f,cfg=lin.design(y,d['m'],detail)
    cfg.update(n=n,m=int(d['m']),detail=detail)
    X=[np.ascontiguousarray(v,dtype=float)for v in f]
    return X,cfg,y
def mesh(y,factor=1.):
    mesh=[]
    a,b=np.triu_indices(5)
    for r,ii in blocks(y,factor):
        t,w=grid(r)
        p=poly(t)
        z=joint.base(joint.coeff(base.pick(y,ii)),p)+np.log(w)
        z-=joint.logsumexp(z,axis=1)[:,None]
        pp=np.ascontiguousarray(np.column_stack([p,p[:,a]*p[:,b]]))
        mesh.append((ii,z,pp))
    return mesh
def stats(mesh,beta,hessian=True):
    n=len(beta)
    out=np.empty((n,20 if hessian else 5))
    norms=np.empty(n)
    for idx,z,P in mesh:
        q=beta[idx]@P[:,:5].T+z
        m=q.max(1)
        q-=m[:,None]
        np.exp(q,out=q)
        mass=q.sum(1)
        norms[idx]=m+np.log(mass)
        out[idx]=(q@(P if hessian else P[:,:5]))/mass[:,None]
    return norms,out
def hessian(x,raw,coef):
    n=len(raw)
    dims=np.cumsum([0]+[s.shape[1]for s in x])
    H=np.eye(dims[-1])*coef
    for p,(a,b)in enumerate(zip(*np.triu_indices(5))):
        moment=(raw[:,5+p]-raw[:,a]*raw[:,b])/n
        v=x[a].T@(x[b]*moment[:,None])
        H[dims[a]:dims[a+1],dims[b]:dims[b+1]]+=v
        if b>a:H[dims[b]:dims[b+1],dims[a]:dims[a+1]]+=v.T
    return H
def system(x,mesh,t,w,reg,hess=True):
    dims=np.cumsum([z.shape[1]for z in x])[:-1]
    vals=np.column_stack([z@v for z,v in zip(x,np.split(w,dims))])
    Z,M=stats(mesh,vals,hess)
    loss=np.mean(Z-(t*vals).sum(1))+.5*reg*np.dot(w,w)
    dev=(M[:,:5]-t)/len(t)
    g=np.concatenate([a.T@dev[:,j]for j,a in enumerate(x)])+reg*w
    return loss,g,hessian(x,M,reg)if hess else None
def minimize(x,mesh,t,reg,w0=None,tol=2.e-8):
    nt=sum(z.shape[1]for z in x)
    w=np.zeros(nt) if w0 is None else w0.copy()
    l=0
    for i in range(20):
        loss,g,H=system(x,mesh,t,w,reg)
        if abs(g).max()<tol:break
        step=solve(H,g,assume_a='pos')
        damp=1.
        if g@step>5.e-5:
            while system(x,mesh,t,w-damp*step,reg,False)[0]>loss-1.e-4*damp*(g@step):
                damp*=.5
                l+=1
                if damp<1.e-6:raise ArithmeticError('Line search failed')
        w-=damp*step
    if abs(g).max()>=tol or not np.isfinite(w).all():raise ArithmeticError('Newton failed')
    return w,dict(iterations=i,shrinks=l,loss=loss,gradient=abs(g).max(),parameters=nt)
def solve_case(d,n,methods,detail=1,refit=False):
    clk=time.perf_counter()
    x,defaults,y=plan(d,n,detail)
    B=mesh(y)
    cost=time.perf_counter()-clk
    pars={}
    weights={}
    labels={}
    for name,key,reg in methods:
        t=d['label_'+key][:n,:5]
        assert len(t)==n
        labels[name]=t
        tic=time.perf_counter()
        w,diag=minimize(x,B,t,reg)
        elapsed=time.perf_counter()-tic
        pars[name]=dict(**defaults,**diag,reg=reg,key=key,setup=cost,fit=elapsed,refined=0,
                        max_grid=int(orders(y).max()),avg_grid=float(orders(y).mean()))
        weights[name]=w
    del B
    tic=time.perf_counter()
    fine=mesh(y,1.5)
    fine_setup=time.perf_counter()-tic
    for name,key,reg in methods:
        q=pars[name];t=labels[name];w=weights[name]
        clock=time.perf_counter()
        f,g,H=system(x,fine,t,w,reg)
        check=solve(H,g,assume_a='pos')
        q.update(fine_gradient=abs(g).max(),objective_discrepancy=abs(f-q['loss']),
            weight_shift=np.linalg.norm(check),upper_bound=(g@g)/(2.*reg),fine_setup=fine_setup)
        if refit or abs(g).max()>1.e-7:
            wf,diag=minimize(x,fine,t,reg,w,tol=1.e-10)
            q.update(refined=1,refined_weight_diff=abs(w-wf).max(),
                     refined_gradient=diag['gradient'],refined_objective=diag['loss'])
            w=wf
        for j,b in enumerate(np.split(w,np.cumsum([z.shape[1]for z in x])[:-1])):q['b'+str(j)]=b
        q['fine_time']=time.perf_counter()-clock
    return pars
def check():
    from duo_challenger_metric import linear_score
    rows=[]
    for m,u in DEV:
        if u>0:continue
        d=dev_high(m,u)
        q=solve_case(d,2048,[('main','local4',.015),('plain','hard',.05)],refit=True)
        p=read_data(m,u,False,True)
        a=linear_score(p,{**q,'null':None})
        for key,v in q.items():
            coef=lin.output(p['y'],v)
            flip={a:-b if a in ('s','odd')else b for a,b in p['y'].items()}
            err=abs(lin.output(flip,v)-coef*np.array([-1.,-1.,1.,1.,1.])).max()
            assert err<1.e-12
            row=dict(m=m,u=u,method=key,err=err,gain=a[key][:,0].mean(),base=a['null'][:,0].mean(),
                   **{k:v[k]for k in ('parameters','iterations','gradient','fine_gradient','refined_weight_diff','fit','setup')})
            print(row,flush=True)
            rows.append(row)
        save('duo_challenger_newton',rows)
if __name__=='__main__':check()
