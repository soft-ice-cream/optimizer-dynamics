"""Post hoc control for A. Same checkpoint, same batches, no parameter updates.
The A/B forecasts and pass criteria remain those in confirm_plan.md.
"""
from confirm import ROOT,SEEDS,POOLS,base,torch,np,F,data_split,batches,K,B,M
from torch.func import functional_call, jvp
import csv
import time

ETA=1.e-4
T=M*K


def mapped(seed,j):
    # Coefficients in the original pre-pooling batch order. Center within
    # each original epoch, which changes the response by a path-independent
    # constant because all m gradients there sum to the full gradient times m.
    plans=batches(seed,j)
    rr=plans[1].reshape(T,B).cpu().numpy()
    lookup={a.tobytes():i for i,a in enumerate(rr)}
    assert len(lookup)==T
    q=np.arange(K,dtype=float)
    q=np.stack([np.ones(K)/K,6*(q+1)*(K-q)/(K*(K+1)*(K+2))]).repeat(M,axis=1)/M
    # Explicit lower triangular impulse response. Position at t is pre-update.
    lag=np.arange(T)[:,None]-np.arange(T)[None,:]
    c=-(q@((1-.9**np.maximum(lag,0))/.1))
    assert np.all(c[:,-1]==0)
    coeffs=[]
    for p in POOLS:
        ids=np.asarray([lookup[a.tobytes()] for a in plans[p].view(T,B).cpu().numpy()])
        np.testing.assert_array_equal(np.sort(ids),np.arange(T))
        cw=c[:,np.argsort(ids)].reshape(2,K,M)
        np.testing.assert_array_equal(cw.reshape(2,T)[:,ids],c)
        coeffs.append(cw-cw.mean(-1,keepdims=True))
    a=np.asarray(coeffs).reshape(6,K,M).transpose(1,0,2).copy()
    return plans[1],torch.tensor(a,dtype=torch.float32,device="cuda")


class Grads:
    def __init__(self,train):
        self.x,self.y=train
        self.net=base.model().cuda().to(memory_format=torch.channels_last)
        self.idx=torch.arange(B,device="cuda")
        self.params=list(self.net.parameters())
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.measure()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.measure()
        self.bank=torch.empty((M,len(self.g)),device="cuda")

    def measure(self):
        self.net.zero_grad(set_to_none=True)
        z=self.net(self.x.index_select(0,self.idx).contiguous(memory_format=torch.channels_last))
        F.cross_entropy(z,self.y[self.idx]).backward()
        self.g=torch.cat([p.grad.reshape(-1) for p in self.params])

    @torch.no_grad()
    def response(self,seed,j):
        ids,c=mapped(seed,j)
        effect=torch.zeros((6,len(self.g)),dtype=torch.float64,device="cuda")
        for epoch in range(K):
            for slot,idx in zip(self.bank,ids[epoch]):
                self.idx.copy_(idx)
                self.graph.replay()
                slot.copy_(self.g)
            effect += c[epoch] @ self.bank
        assert torch.isfinite(effect).all()
        return effect.float()

    def score_derivative(self,vec,val,verify):
        pars={k:v.detach() for k,v in self.net.named_parameters()}
        tangents={}
        start=0
        for k,v in pars.items():
            tangents[k]=vec[start:start+v.numel()].view_as(v).contiguous(memory_format=(
                torch.channels_last if v.ndim==4 else torch.contiguous_format))
            start+=v.numel()
        assert start==len(vec)
        vals=[]
        for x,y in zip(val[0].split(128),val[1].split(128)):
            def logtrue(d):
                logits=functional_call(self.net,d,(x,))
                return logits.double().log_softmax(-1).gather(1,y[:,None])[:,0]
            with torch.no_grad():
                deriv=jvp(logtrue,(pars,),(tangents,))[1]
            if verify and not vals:
                out=logtrue(dict(self.net.named_parameters()))
                ref=torch.cat([g.reshape(-1) for g in torch.autograd.grad(out.mean(),self.params)])
                back=(ref.double()@vec.double()).item()
                front=deriv.mean().item()
                assert abs(front-back)<.0002*(1+abs(back)),(front,back)
            vals.append(deriv)
        return torch.cat(vals).cpu().numpy()


def run():
    train,val=data_split()
    g=Grads(train)
    clock=time.perf_counter()
    rows=[]
    for seed in SEEDS:
        folder=ROOT/str(seed)
        table=folder/"frozen_control.npz"
        if not table.exists():
            state=torch.load(folder/"root.pt",weights_only=True,map_location="cuda")
            with torch.no_grad():
                torch._foreach_copy_(g.params,list(state[:len(g.params)]))
            pred=[]
            for j in range(4):
                vecs=g.response(seed,j)
                arr=[g.score_derivative(v,val,j==0) for v in vecs]
                pred.append(np.array(arr).reshape(3,2,-1))
            pred=np.asarray(pred)
            assert np.isfinite(pred).all()
            np.savez(table,derivative=pred)
        with np.load(table) as f:
            pred=ETA*f["derivative"]
        actual=[]
        labels=val[1].cpu().numpy()
        for j in range(4):
            with np.load(folder/f"A{j}.npz") as f:
                actual.append(f["logp"][...,np.arange(len(labels)),labels])
        actual=np.array(actual)
        s=pred-pred.mean(0)
        a=actual-actual.mean(0)
        approx=.5*(s*s).mean((0,3))
        observed=.5*(a*a).mean((0,3))
        cos=(s*a).mean((0,3))/(2*np.sqrt(approx*observed))
        for k,p in enumerate(POOLS):
            rows.append(dict(seed=seed,pool=p,frozen_U=approx[k,0],frozen_W=approx[k,1],
                             frozen_ratio=approx[k,1]/approx[k,0],observed_U=observed[k,0],
                             observed_W=observed[k,1],observed_ratio=observed[k,1]/observed[k,0],
                             cos_U=cos[k,0],cos_W=cos[k,1]))
        print(seed,"r_frozen",np.round(approx[:,1]/approx[:,0],4),
              "elapsed",round(time.perf_counter()-clock,2),flush=True)
    with (ROOT/"frozen_control.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run()
