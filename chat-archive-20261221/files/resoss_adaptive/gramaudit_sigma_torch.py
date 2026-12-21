"""CPU-only training side of the two-initialization reflection diagnostic."""
from common import np,sys,time
import io,json,struct
from slowpair_fit import Settings,tensor,train_many,evaluate,torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
KEYS=('anchor','mirror','independent','average','denser')


def solve(d):
    n=len(d['train_t'])
    cfg=Settings(method='ant',cv='unit',n=2*n,batch=128,steps=120,width=16)
    base=tensor({k[6:]:v for k,v in d.items()if k.startswith('train_')},device='cpu')
    test=tensor({k[5:]:v for k,v in d.items()if k.startswith('test_')},device='cpu')
    b=float(d['b'])
    seed=int(d['seed'])
    seeds=[seed+100,seed+102]
    ds=[]
    for name in KEYS:
        u=torch.as_tensor(d[name],dtype=torch.float64,device='cpu')
        ds.extend([dict(**base,mp=u[:,0],ma=u[:,1])]*2)
    tic=time.perf_counter()
    W,_=train_many(ds,b,cfg,seeds*len(KEYS),dtype=torch.float64)
    trains=time.perf_counter()-tic
    separate=0.
    if int(d['pilot']):
        O,_=train_many(ds[:1],b,cfg,seeds[:1],dtype=torch.float64)
        separate=max(torch.max(torch.abs(x[:1]-z)).item()for x,z in zip(W,O))
        assert separate<1.e-10,separate
    pred=np.stack([u.detach().cpu().numpy()for u in evaluate(test,W,b,cfg)],axis=1)
    vals=pred.reshape(len(KEYS),2,2,-1)
    a,r,i,m,k=vals
    t=d['test_t']
    y=np.stack([t,-t],axis=0)
    def loss(x):
        return np.mean((x-y)**2)
    def same(z):
        return loss(z.mean(0))
    def cross(z,w):
        return .5*(loss(.5*(z[0]+w[1]))+loss(.5*(w[0]+z[1])))
    def gain(z,w):
        return .25*np.mean((z[0]-w[0])*(z[1]-w[1]))
    ordinary=.5*(same(a)+same(r))
    mirror=cross(a,r)
    delta=gain(a,r)
    independent=.5*(cross(a,i)+cross(r,i))
    independent_ordinary=.5*(ordinary+same(i))
    delta_iid=.5*(gain(a,i)+gain(r,i))
    discrepancy=max(abs(ordinary-mirror-delta),abs(independent_ordinary-independent-delta_iid))
    assert discrepancy<1.e-12
    prior=np.clip(b*np.stack([d['test_p'].sum(1),d['test_q'].sum(1)]),-1.,1.)
    large=np.clip(d['large'], -1.,1.)
    row=dict(ordinary=ordinary,mirror=mirror,iid=independent,denser=same(k),
             average=same(m),prior=loss(prior),large=loss(large),
             ordinary_gain=delta,iid_gain=delta-delta_iid,
             denser_gain=same(k)-mirror,average_gain=same(m)-mirror,
             prior_gain=loss(prior)-mirror,large_gain=loss(large)-mirror,
             iid_direct=independent-mirror,ordinary_anchor=same(a),raw_anchor=loss(a),
             full_check=discrepancy,separate=separate,train_ten=trains)
    assert all(np.isfinite(v)for v in row.values())
    return {k:float(v)for k,v in row.items()}


def main():
    # A length-delimited NumPy archive allows a separate simulator environment
    # without writing or retaining per-record training data. Pickle stays off.
    while True:
        buf=sys.stdin.buffer.read(8)
        if not buf:return
        n=struct.unpack('<Q',buf)[0]
        if not n:return
        if n>128*1024**2:raise ValueError('Unexpected training archive size')
        raw=sys.stdin.buffer.read(n)
        if len(raw)!=n:raise EOFError
        with np.load(io.BytesIO(raw),allow_pickle=False)as src:
            d={k:src[k]for k in src}
        print(json.dumps(solve(d),allow_nan=False),flush=True)


if __name__=='__main__':main()
