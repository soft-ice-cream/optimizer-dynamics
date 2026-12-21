"""Independent six-start paired confirmation. The design is fixed in confirm_plan.md."""
import pilot as base
from pilot import torch, F, np, M, B, OUT
from pool_resnet import data_split, batches, flat, load_flat, K, POOLS
import time
from pathlib import Path
import json

SEEDS = tuple(range(1002, 1008))
P, H = 4, 3
ROOT = OUT/"confirm"
PLAN = Path(__file__).with_name("confirm_plan.md")


class Engine(base.Engine):
    def step(self):
        # CUDA graph pointers stay fixed. Double master avoids losing small steps
        # against float32 weights. Cast only the model used in forward/backward.
        if not hasattr(self, "master"):
            self.master = [p.detach().double() for p in self.params]
            self.acc = [torch.zeros_like(p) for p in self.master]
        self.net.zero_grad(set_to_none=True)
        logits = self.net(self.x.index_select(0,self.ix).contiguous(memory_format=torch.channels_last))
        F.cross_entropy(logits,self.y[self.ix]).backward()
        with torch.no_grad():
            torch._foreach_add_(self.acc, self.master)
            torch._foreach_mul_(self.vel,.9)
            torch._foreach_addcmul_(self.vel,[p.grad for p in self.params],[self.eta]*len(self.params))
            torch._foreach_add_(self.master,self.vel)
            torch._foreach_copy_(self.params,self.master)

    @torch.no_grad()
    def reset(self, seed):
        super().reset(seed)
        torch._foreach_copy_(self.master,self.params)
        torch._foreach_zero_(self.acc)

    def snap(self):
        return tuple(x.detach().clone() for x in self.master+self.vel)

    @torch.no_grad()
    def begin(self, state, zero=False):
        torch._foreach_copy_(self.master+self.vel,list(state))
        torch._foreach_copy_(self.params,self.master)
        torch._foreach_zero_(self.acc)
        if zero:
            torch._foreach_zero_(self.vel)
            assert flat(self.vel).count_nonzero().item()==0

    def validate(self):
        self.reset(991)
        ref = base.model().cuda().to(memory_format=torch.channels_last)
        tmp = self.snap()
        acc = torch.zeros_like(flat(self.master))
        ids = base.plan(249319,1,"rr")
        errs = []
        for j,idx in enumerate(ids):
            lr = (.01,.001,.0001,.0001)[min(j,3)]
            pre = flat(self.master)
            acc += pre
            if j in (0,1,2,M-1):
                ref.load_state_dict(self.net.state_dict())
                ref.zero_grad(set_to_none=True)
                F.cross_entropy(ref(self.x.index_select(0,idx).contiguous(memory_format=torch.channels_last)),
                                self.y[idx]).backward()
                pred = .9*flat(self.vel)-lr*flat([p.grad for p in ref.parameters()])
            self.train(idx[None],lr)
            if j in (0,1,2,M-1):
                errs.append((flat(self.vel)-pred).abs().max().item())
            assert torch.equal(pre+flat(self.vel),flat(self.master))
            assert torch.equal(flat(self.master).float(),flat(self.params).float())
        acc_error = (acc-flat(self.acc)).abs().max().item()
        assert acc_error<1e-12 and max(errs)<1.e-5
        self.begin(tmp,zero=True)
        assert torch.equal(flat(self.master),flat(tmp[:len(self.params)]))
        self.checks = dict(pre_sum_max=acc_error, velocity_errors=errs)
        print("graph checks", self.checks, flush=True)

    def path(self, state, ids, lr, val, history=False):
        self.begin(state,zero=not history)
        bars=[]
        for steps in ids:
            torch._foreach_zero_(self.acc)
            self.train(steps,lr)
            bars.append(flat(self.acc)/M)
        assert len(bars)==K
        y=torch.stack(bars)
        j=torch.arange(K,dtype=torch.float64,device=y.device)
        w=6*(j+1)*(K-j)/(K*(K+1)*(K+2))
        vecs=[y.mean(0),w@y]
        if history:
            vecs.extend(y[t:t+4].mean(0) for t in (0,6,12))
        preds=[]
        for vec in vecs:
            load_flat(self.net,vec)
            preds.append(self.scores(val))
        logp=np.stack(preds)
        assert np.isfinite(logp).all()
        return logp


def persist(path, data):
    # Publish only completed files, so an interrupted run can restart.
    tmp=path.with_suffix(".pending")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("wb") as f:
        if path.suffix==".pt":
            torch.save(data,f)
        else:
            np.savez(f,**data)
    tmp.replace(path)


def checkpoint(eng, path, build):
    if path.exists():
        return torch.load(path,weights_only=True,map_location="cuda")
    build()
    state=eng.snap()
    persist(path,tuple(a.cpu() for a in state))
    return state


def run():
    ROOT.mkdir(exist_ok=True)
    copy=ROOT/"protocol.md"
    if not copy.exists():
        copy.write_bytes(PLAN.read_bytes())
    assert copy.read_bytes()==PLAN.read_bytes()
    train, val = data_split()
    eng=Engine(train)
    meta=dict(seeds=SEEDS, pairs=P, histories=H, K=K, beta=.9, m=M,
              torch=torch.__version__, gpu=torch.cuda.get_device_name(),checks=eng.checks,
              A=dict(lr=.0001,initial_velocity=0,pools=POOLS),
              B=dict(lr=.001,history_epochs=24,shared_suffix=True))
    if not (ROOT/"config.json").exists():
        (ROOT/"config.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    labels=val[1].cpu().numpy()
    if not (ROOT/"labels.npz").exists():
        persist(ROOT/"labels.npz",dict(y=labels))
    with np.load(ROOT/"labels.npz") as d:
        np.testing.assert_array_equal(labels,d["y"])
    start=time.perf_counter()
    for seed in SEEDS:
        folder=ROOT/str(seed)
        folder.mkdir(exist_ok=True)
        def prefix():
            eng.reset(seed)
            eng.train(base.plan(9823000+seed,6,"rr"),.01)
            eng.train(base.plan(7221000+seed,2,"rr"),.001)
        root=checkpoint(eng,folder/"root.pt",prefix)
        for j in range(P):
            path=folder/f"A{j}.npz"
            if path.exists():
                continue
            t=time.perf_counter()
            ids=batches(seed,j)
            lp=np.stack([eng.path(root,ids[p],.0001,val) for p in POOLS])
            elapsed=time.perf_counter()-t
            persist(path,dict(logp=lp,seconds=elapsed,seed=seed,index=j))
            print(seed,"A",j+1,"block",round(elapsed,1),"total",round(time.perf_counter()-start,1),flush=True)
        histories=[]
        for h in range(H):
            def advance():
                eng.begin(root)
                eng.train(base.plan(37100000+seed*100+h,24,"rr"),.001)
            histories.append(checkpoint(eng,folder/f"history{h}.pt",advance))
        for j in range(P):
            path=folder/f"B{j}.npz"
            if path.exists():
                continue
            t=time.perf_counter()
            ids=base.plan(42100000+seed*100+j,K,"rr").view(K,M,B)
            lp=np.stack([eng.path(s,ids,.001,val,history=True) for s in histories])
            elapsed=time.perf_counter()-t
            persist(path,dict(logp=lp,seconds=elapsed,seed=seed,index=j))
            print(seed,"B",j+1,"block",round(elapsed,1),"total",round(time.perf_counter()-start,1),flush=True)
        del root,histories
    print("complete",round(time.perf_counter()-start,2), flush=True)


if __name__=="__main__":
    run()
