"""Post-hoc contrast: keep per-example GGN terms, then restore initial drift.
Use the same 64 reshufflings as branches.py. The common-GGN reference in that
file is exact in the four measured directions, as its eigenmodes decouple.
"""
from common import *
from branches import PATHS,EPOCHS,KSET,variance

def action(task,x,h,p,y,Q,w):
    # J_i^T[(p_i-y_i)+L_i J_i delta], where L_i is loss curvature wrt logits
    u,v=unpack(w,x.size(-1))
    dz=((x@u)*(1-h*h))@Q+h@v[:,:-1]+v[:,None,-1,:]
    if task==0: dz=p*(dz-(p*dz).sum(-1,keepdim=True))
    elif task==1: dz=p*(1-p)*dz
    a=(p-y+dz)/x.size(1)
    gu=x.transpose(1,2)@((a@Q.T)*(1-h*h))
    gv=torch.cat((h.transpose(1,2)@a,a.sum(1,keepdim=True)),1)
    return torch.cat((gu.flatten(1),gv.flatten(1)),1)

def run(task,r):
    x,y=data(task,r,('x','y'))
    lr=BASE[task]
    idx=batches(len(x),EPOCHS,PATHS,'rr',noise_seed(task,r,1))
    ids=ten(idx,torch.long)
    with np.load(OUT/f'branch_{task}_{r}.npz')as d:
        w0,v0=ten(d['w0']),ten(d['v0'])
        l,V=d['l'],d['V']
    U,W=unpack(w0,x.shape[1])
    Q=W[0,:-1]
    h,z=fwd(x[None],U,W)
    h,z=h[0],z[0]
    p=z.softmax(-1)if task==0 else z.sigmoid()if task==1 else z
    full=action(task,x[None],h[None],p[None],y[None],Q,torch.zeros_like(w0))
    w=torch.zeros(2*PATHS,w0.size(1),device=DEV)
    v=torch.zeros_like(w)
    v[PATHS:]=v0
    # Cross-check a nonzero displacement against dense double-precision Jacobians.
    sel=idx[0,0,:2]
    g,M,_=build(task,x.cpu().double().numpy(),y.cpu().double().numpy(),
                U[0].cpu().double().numpy(),W[0].cpu().double().numpy())
    M=M.reshape(len(x),y.shape[-1],-1)
    vec=np.random.default_rng(r).normal(0,.03,(2,w.shape[-1]))
    check=np.array([g[s].mean(0)+m.T@(m@u)/B
                 for s,u in zip(sel,vec) for m in [M[s].reshape(-1,len(u))]])
    a=ids[0,0,:2]
    error=float(np.abs(action(task,x[a],h[a],p[a],y[a],Q,ten(vec)).cpu().numpy()-check).max())
    assert error<2e-6,error
    del g,M
    bars=[]
    for blocks in ids:
        acc=torch.zeros_like(w,dtype=torch.float64)
        for ji in blocks:
            j=ji.repeat(2,1)
            acc+=w
            G=action(task,x[j],h[j],p[j],y[j],Q,w)
            G[:PATHS]-=full
            v=BETA*v-lr*G
            w=w+v
        bars.append((acc/len(blocks))@ten(V,torch.float64))
    bar=torch.stack(bars).cpu().numpy()
    rows=[]
    for k in KSET:
        for name in ('mean','kay'):
            ybar=np.einsum('i,ijk->jk',windows(k)[name],bar[-k:])
            y1,y2=np.split(ybar,2)
            rows.append(dict(task=task,r=r,K=k,method=name,centered=variance(y1,l),
                              drift=variance(y2,l),maxerr=error))
    return rows
if __name__=='__main__':
    t=time.perf_counter()
    for task in range(3):
        rows=[]
        for r in range(420,428):
            rows.extend(run(task,r))
            print(task,r,rows[-1]['drift'],round(time.perf_counter()-t,1),flush=True)
        write(f'tangent_{task}',rows)
