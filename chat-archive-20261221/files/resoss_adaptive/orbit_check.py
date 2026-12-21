"""Check angular mixture and the EM update on stored validation quadrature."""
from orbit_net import *
def direct(v,b,p,offset=False):
    J=v.shape[1];U=gates(J,p);idx=b['ids']
    H=np.clip(b['E'][idx][:,:,:2*J-1]@U,0.,1.)
    X=b['points'].astype(float)
    u,V=invert(v.reshape(-1,14))
    V+=np.eye(4)-outer(u,u)
    F=np.linalg.inv(V).reshape(len(v),J,4,4)
    u=u.reshape(len(v),J,4)
    z=X[:,:,None,:]-u[:,None]
    Q=np.einsum('nlki,nkij,nlkj->nlk',z,F,z)
    r=.5*(inner(X,X)[:,:,None]+np.linalg.slogdet(F)[1][:,None]-Q)
    a=logsumexp(np.log(np.maximum(1.e-38,H))+r,axis=2)
    lp=b['logw'].astype(float)
    x=logsumexp(lp+a,axis=1)-logsumexp(lp,axis=1)
    if offset:
        price=np.exp(lp-logsumexp(lp,axis=1)[:,None])
        return x,(price[:,:,None]*H*r).sum((1,2))
    return x
def check(device='cpu'):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for k in 'ABG':
        d=DESIGNS[k]
        v=load(orbitfile(k,0));a=v['a'];bb=v['b']
        n=128
        b={k:x[:n]if k!='E'else x for k,x in bb.items()}
        for J in (3,5):
            cases=[Branch('plain'),Branch(),Branch(prior=.4)]
            c,g=labels(a,cases,n,J,device,torch.float64)
            R=np.random.default_rng(3933000000+1000*'ABG'.index(k)+J)
            shape=(len(cases),n,J,14)
            v0=torch.tensor(.17*R.normal(size=shape),device=device,requires_grad=True)
            z=torch.tensor(R.normal(size=shape),device=device)
            fn=lambda v:objective_gate(v,g,slice(None))
            val=fn(v0);grad=torch.autograd.grad(val.sum(),v0)[0]
            h=1.e-5
            graderr=abs((fn(v0+h*z)-fn(v0-h*z))/(2.*h)-(grad*z).sum((2,3))).max().item()
            y=torch.zeros_like(v0,requires_grad=True)
            a0=torch.autograd.grad(-fn(y).sum(),y)[0].cpu().numpy()
            q=g['Y'].cpu().numpy().copy()
            q[:,:,:,4:8]*=-np.sqrt(2.)
            q[:,:,:,8:]*=-1.
            err=abs(a0-q).max()
            # Check a single direct validation trajectory mixture and the
            # likelihood majorization using its exact frozen responsibilities.
            w=list(train_mix(a,d,cases,3933300000+J,2048,J,(12,),device))[0][1]
            w[1]['variation']=0.
            s,r=scoreval(b,w,device)
            refs=[];gaps=[]
            for m in w:
                x=activated(b,m);u=infer(b,m)
                l,e=direct(u,b,float(m['prior']),True)
                refs.append(l);gaps.append(l-e)
            gap=np.min(gaps)
            calc=abs(r-np.array(refs).T).max()
            occ=abs(g['mass'].sum(-1)-1.).max().item()
            assert max(err,graderr,calc,occ)<1.e-5 and gap>-1.e-10
            row=dict(group=k,J=J,derivative=graderr,slope=err,score=calc,min_gap=gap,mass=occ)
            rows.append(row);print(row,flush=True)
    save('orbit_check',rows)
if __name__=='__main__':check(*sys.argv[1:])
