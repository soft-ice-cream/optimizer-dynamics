"""Learn corrections to an augmented Galerkin method. Independent K-orthogonal bases for both clocks."""
from response_transfer import *
from response_solver import _col,_dot,_ratio,_rhs,_masked

def rank_apply(x):
    # Remove the global detuning from the diagonal blocks, then add it as a single rank-one correction.
    h=x['H'][:,None]
    no=dict(x,H=np.zeros_like(x['H']))
    solve=rs.preconditioner(no,'block')
    u=solve(np.broadcast_to(h,x['W'].shape))
    den=1./rs.RANK+_dot(h,u)
    def apply(r):
        a=solve(r)
        return a-u*_col(_dot(h,a)/den)
    return apply
class TrialSpace:
    """Incremental projection onto all proposed directions, one matrix-vector product per call."""
    def __init__(self,x):
        self.x=x
        self.basis=[]
        self.rhs=_rhs(x)
        self.res=self.rhs
        self.w=np.zeros_like(x['W'])
        self.add(x['W'])
    def add(self,v):
        d=_masked(v)
        for _ in range(2):
            for u,ku in self.basis:
                d-=u*_col(_dot(d,ku))
        tiny=_dot(d,d)<=(64.*rs.EPS64)**2*_dot(v,v)
        d[tiny]=0.
        kd=rs.matvec(self.x,d)
        norm=np.sqrt(np.maximum(_dot(d,kd),0.))
        inv=_col(_ratio(np.ones_like(norm),norm))
        u=d*inv;ku=kd*inv
        self.basis.append((u,ku))
        a=_col(_dot(u,self.res))
        self.w=self.w+a*u
        self.res=self.res-a*ku
        return self.w
def prepare(x,pre):
    if pre=='rank':return rank_apply(x)
    return rs.preconditioner(x,pre)
def local_input(x,state,ap,diag,use='all'):
    u=state.w
    g=ap(state.res)
    d=state.res/diag
    h=np.log(diag)
    z=x['X']
    if use=='all':
        features=np.concatenate([z,h,u,g,d],-1)
    elif use=='dyn':
        features=np.concatenate([h,g,d],-1)
    elif use=='basic':
        features=np.concatenate([g,d],-1)
    elif use=='block':
        features=g
    else:raise KeyError(use)
    return dict(x,X=features,W=u+g)
def make_path(x,steps=2,pre='rank',mode='conv',use='all',seed=0,width=32,iters=600,loss='variational',teacher=None):
    p=TrialSpace(x)
    diag=rs._diag(x)
    ap=prepare(x,pre)
    bank=[]
    for j in range(steps):
        s=local_input(x,p,ap,diag,use)
        model=fit_layer(s,.06,mode,seed+100*j,width=width,steps=iters,loss=loss,teacher=teacher)
        model.update(pre=pre,use=use)
        p.add(forward(s,model)-p.w)
        bank.append(model)
    return bank
def path(x,bank=None,pre='block',steps=2):
    if bank is not None:
        pre=str(bank[0]['pre']);steps=len(bank)
    ap=prepare(x,pre)
    diag=rs._diag(x) if bank is not None else None
    p=TrialSpace(x)
    yield p.w
    for j in range(steps):
        if bank is None:v=ap(p.res)
        else:
            s=local_input(x,p,ap,diag,str(bank[j]['use']))
            v=forward(s,bank[j])-p.w
        yield p.add(v)
def validate():
    torch.set_num_threads(1)
    z=sa.draw(128,1011100000,.06,0.,'off',view='raw')[:,0]
    x=fast_x(z,.06)
    g=dense_target(x);b=product(x,g)[1]
    err={}
    def collect(k,v):err[k]=max(float(np.max(np.abs(v))),err.get(k,0.))
    for pre in ('diag','block','rank'):
        p=TrialSpace(x);f=prepare(x,pre)
        if pre=='rank':
            D=rs._blocks(dict(x,H=np.zeros_like(x['H'])))
            h=x['H'][:,None]
            y=f(p.res)
            collect('rank',np.einsum('...ij,...j->...i',D,y)+rs.RANK*h*_col(_dot(h,y))-p.res)
        vs=list(path(x,pre=pre,steps=4))
        if pre!='rank':
            other=rs.galerkin(x,steps=tuple(range(5)),pre=pre)
            for j,o in other.items():collect('basis',o-vs[j])
        for j in range(4):
            old=p.w
            new=p.add(f(p.res))
            collect('copy',new-vs[j+1])
            collect('increase',np.maximum(0.,quadratic(new-g,x)-quadratic(old-g,x)))
            collect('invariant',_dot(new,p.rhs)-quadratic(new,x))
        collect('duplicate',p.add(p.w)-vs[-1])
        collect('target',p.add(g)-g)
    t=make_path(x,seed=1011100100,width=8,iters=10)
    save_bank(ROOT/'space_check.npz',t)
    a=load_bank(ROOT/'space_check.npz')
    for v,w in zip(path(x,t),path(x,a)):
        collect('storage',v-w)
        collect('normal',quadratic(v,x)-product(x,v)[1])
    print(err,flush=True)
    assert max(err.values())<5.e-9
    record('space_check',err)
def study():
    torch.set_num_threads(1)
    z=sa.draw(3072,1012100000,.06,0.,'off',view='raw')[:,0]
    train=make_data(z,.06)
    data=[]
    for k,(t,eps,s) in enumerate([(12,.06,False),(6,.06,False),(48,.06,False),(24,.015,True)]):
        y=physical_series(1012200000+1000*k,256,t,eps,.5,s)
        x=fast_x(y,eps)
        g=grid(y,fetch(y,eps),eps,p=5,physical=True)
        data.append((t,eps,s,x,unit_system(x,eps),g))
    rows=[]
    def test(key,bank=None,pre='rank'):
        for t,eps,s,x,q,g in data:
            for j,w in enumerate(path(q,bank,pre,steps=4)):
                rows.append(dict(name=key,t=t,eps=eps,stress=int(s),kv=j+1,**assess(x,w,g,.5)))
        save('space_dev',rows)
        print(key,[round(100*r['excess'],4) for r in rows if r['name']==key and r['kv'] in (2,3)],flush=True)
    for pre in ('diag','block','rank'):test(pre,pre=pre)
    for j,(mode,use,pre) in enumerate([('conv','all','block'),('conv','all','rank'),('conv','dyn','rank'),
                    ('conv','basic','rank'),('plain','dyn','rank'),('conv','block','rank')]):
        name=f'{mode}_{use}_{pre}'
        now=time.perf_counter()
        model=make_path(train,mode=mode,use=use,pre=pre,seed=1012300000+1000*j)
        save_bank(ROOT/f'space_{name}.npz',model)
        print(name,'fit seconds',round(time.perf_counter()-now,1),flush=True)
        test(name,model)
if __name__=='__main__':validate();study()
