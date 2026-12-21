"""State-tracking experiment. Python 3, NumPy, PyTorch. No external data.

Run: python track.py
      python track.py --replay
      python track.py --seeds 42 --out quick
All test permutations and the full ground truth table are confined to evaluation.
All seeds have one checkpoint at a fixed training budget. CPU float32 at train
time. Quantized weights, float64 inference. Certificate uses integer arithmetic.
"""
import argparse
import csv
import itertools
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

D = 12
CLASSES = 120
TEMP_INV = 512
SCALE = 2**14
LENGTHS = (32, 64, 128, 256, 512)
NTEST = 1024
STEPS = 500
SEEDS = tuple(range(42, 52))
TASKS = {"swaps":64, "full":256}


def alphabet(task, seed):
    """Scramble operation IDs and output IDs independently."""
    rng = np.random.default_rng(180000 + seed)
    states = np.array(list(itertools.permutations(range(5))))
    states = states[rng.permutation(CLASSES)]
    ops = states.copy()
    if task == "swaps":
        ops = ops[(ops != np.arange(5)).sum(1) <= 2]
    ops = ops[rng.permutation(len(ops))]
    return states, ops


def generate(task, seed, count, length, stream):
    """Run the permutation process from the canonical starting arrangement.
    Targets are the 120-way output IDs for every prefix. No BOS label supplied.
    """
    states, ops = alphabet(task,seed)
    x = np.random.default_rng(200000*stream + seed).integers(len(ops),size=(count,length))
    # Mixed-radix name for each output, used by the data generator only.
    digits = 5**np.arange(5)
    lab = np.full(5**5,-1,dtype=np.int64)
    lab[states @ digits] = np.arange(len(states))
    v = np.tile(np.arange(5), (count,1))
    y = np.empty_like(x)
    for i in range(length):
        v = np.take_along_axis(v, ops[x[:,i]], axis=1)
        y[:,i] = lab[v @ digits]
    assert y.min() >= 0
    return x,y


def observed(x,y):
    prev = np.full_like(y,CLASSES)
    prev[:,1:] = y[:,:-1]
    triples = np.stack((x,prev,y),axis=-1).reshape(-1,3)
    return np.unique(triples, axis=0)


def fit(triples,n_ops,seed,objective="align"):
    """Learned state embeddings plus a linear map for each operation ID.
    This function sees only observed training triples. No permutation prior,
    group composition, full transition table or ground truth initial ID.
    """
    a,b,y = torch.from_numpy(triples.T.copy()).long()
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(n_ops,D,D) / math.sqrt(D))
    emb = torch.nn.Parameter(torch.randn(CLASSES+1,D))
    opt = torch.optim.Adam([w,emb],lr=.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)

    def code():
        return F.normalize(emb-emb[:CLASSES].mean(0))

    for _ in range(STEPS):
        c = code()
        z = c @ w
        bank = c[:CLASSES]
        if objective=="align":
            align = (z[a,b]-c[y]).square().sum(1).mean()
            repel = torch.logsumexp(10*(bank @ bank.T-1),1).mean()
            loss = align+.05*repel
        elif objective=="ce":
            loss = F.cross_entropy(10*(F.normalize(z[a,b]) @ bank.T),y)
        else:
            raise ValueError(objective)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        return tuple((v*SCALE).round().long().numpy() for v in (code(),w))


def oracle(task,seed):
    """Independent exhaustive validator, using tuple indexing instead of generate()."""
    states,ops = alphabet(task,seed)
    label = {tuple(s):i for i,s in enumerate(states)}
    return np.array([[label[tuple(s[j] for j in op)]
                      for s in [*states,tuple(range(5))]] for op in ops],dtype=np.int64)


def certify(c,w,gt,tr):
    # Fixed rational trained weights. Integer products bound the real-arithmetic
    # soft model uniformly over all possible token streams (see PROOF.md).
    assert c.dtype == w.dtype == np.int64
    assert np.max(abs(c)) <= 2*SCALE and np.max(abs(w)) <= 8*SCALE
    assert c.shape==(CLASSES+1,D) and w.shape==(gt.shape[0],D,D)
    # D^2 * 2*8*2 * SCALE^3 < 2^63, including the final subtraction.
    assert D*D*64*SCALE**3 < 2**63
    scores = (c @ w) @ c[:CLASSES].T
    best = scores.argmax(2)
    top = np.take_along_axis(scores,gt[:,:,None],2)
    # Tie or negative margin is always non-certified, even for the first ID.
    np.put_along_axis(scores,gt[:,:,None],np.iinfo(np.int64).min,axis=2)
    gap = top[:,:,0]-scores.max(2)
    lower = int(gap.min())
    norm_ok = bool((c*c).sum(1).max()*10000 <= 10201*SCALE**2)
    op_ok = bool((w*w).sum((1,2)).max() <= 64*SCALE**2)
    ok = bool(norm_ok and op_ok and 20*lower >= SCALE**3)
    seen = np.zeros(gt.shape,dtype=bool)
    seen[tr[:,0],tr[:,1]] = True
    assert np.array_equal(gt[tr[:,0],tr[:,1]],tr[:,2])
    # BOS and the identity arrangement denote the same semantic state. For
    # the coverage statistic count either as seen, even though fitting is
    # blind to this correspondence.
    identity = np.nonzero((gt[:,:CLASSES]==gt[:,[-1]]).all(axis=0))[0]
    assert identity.size==1
    seen[:,identity[0]] |= seen[:,-1]
    novel = ~seen[:,:CLASSES]
    match = (best==gt)
    return dict(parameters=c.size+w.size, seen=int((~novel).sum()),
                unseen=int(novel.sum()), unseen_errors=int((~match[:,:CLASSES]&novel).sum()),
                bos_errors=int((~match[:,-1]).sum()), wrong_or_tied=int((gap<=0).sum()),
                margin_num=lower, min_gap=lower/SCALE**3, norms_ok=norm_ok and op_ok,
                certified=ok)


@torch.inference_mode()
def evaluate(c,w,x,y,mode):
    # No prefix labels are fed back. At each step use only the input ID.
    c, w = (torch.tensor(z,dtype=torch.float64)/SCALE for z in (c,w))
    h = c[-1].expand(len(x),-1).contiguous()
    bank = c[:-1]
    inputs = torch.from_numpy(x.T.copy()).long()
    pred = torch.empty_like(inputs)
    for j,tok in enumerate(inputs):
        z = torch.bmm(h[:,None,:],w.index_select(0,tok)).squeeze(1)
        scores = z @ bank.T
        pred[j] = scores.argmax(1)
        if mode=="soft":
            h = F.softmax(TEMP_INV*scores,dim=-1) @ bank
        elif mode=="hard":
            h = bank.index_select(0,pred[j])
        elif mode=="norm":
            h = F.normalize(z)
        elif mode=="polar":
            # Orthogonal baseline, no attraction. W already projected below.
            h = z
        else:
            raise ValueError(mode)
    return metrics(pred.numpy().T==y)


def metrics(correct):
    out = {}
    for length in LENGTHS:
        ok = correct[:,:length]
        out[f"final_{length}"] = int(ok[:,-1].sum())
        out[f"whole_{length}"] = int(ok.all(1).sum())
        out[f"tokens_{length}"] = int(ok.sum())
    return out


def lookup(tr,n_ops,x,y):
    # The deterministic one-step baseline applies seen edges, else predicts
    # the modal target for this operation among observed distinct triples.
    table = np.zeros((n_ops,CLASSES+1),dtype=np.int64)
    for op in range(n_ops):
        table[op] = np.bincount(tr[tr[:,0]==op,2],minlength=CLASSES).argmax()
    table[tr[:,0],tr[:,1]]=tr[:,2]
    prev = np.full(len(x),CLASSES)
    pred = np.empty_like(y)
    for j in range(x.shape[1]):
        prev = table[x[:,j],prev]
        pred[:,j] = prev
    return metrics(pred==y)


def run(task,seed,out,replay):
    n = TASKS[task]
    m = 11 if task=="swaps" else CLASSES
    x,y = generate(task,seed,n,32,1)
    tr = observed(x,y)
    checkpoint = out / f"{task}_{seed}.npz"
    if replay:
        with np.load(checkpoint,allow_pickle=False) as file:
            c,w = file["c"], file["w"]
    else:
        c,w = fit(tr,m,seed)
        np.savez_compressed(checkpoint,c=c,w=w)
    # No fine tuning, model changes or checkpoint selection past this point.
    gt = oracle(task,seed)
    stats = certify(c,w,gt,tr)
    xx,yy = generate(task,seed,NTEST,max(LENGTHS),2)
    assert np.array_equal(gt[xx[:,0],CLASSES],yy[:,0])
    assert np.array_equal(gt[xx[:,1:],yy[:,:-1]],yy[:,1:])
    base = dict(task=task,seed=seed,ntrain=n,ntest=NTEST)
    u,_,vh = torch.linalg.svd(torch.tensor(w,dtype=torch.float64)/SCALE,full_matrices=False)
    polar = (u@vh).numpy()*SCALE
    rows = []
    for mode in ("soft","norm","polar","lookup"):
        vals = (lookup(tr,m,xx,yy) if mode=="lookup" else
                evaluate(c,polar if mode=="polar" else w,xx,yy,mode))
        rows.append(dict(**base,mode=mode,**vals))
    return dict(**base,**stats), rows


def save(dest,rows):
    with dest.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--replay",action="store_true")
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"runs")
    ap.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("torch",torch.__version__,"numpy",np.__version__)
    start=time.perf_counter()
    all_cert,all_rows=[],[]
    for task in TASKS:
        for seed in args.seeds:
            info,rows = run(task,seed,args.out,args.replay)
            all_rows.extend(rows)
            all_cert.append(info)
            print(task,seed,"unseen",info["unseen"],"errors",info["wrong_or_tied"],
                  "gap",round(info["min_gap"],4),"cert",info["certified"],
                  "correct at 512",*[r["final_512"] for r in rows],flush=True)
    for key,rows in (("certificates",all_cert),("sequences",all_rows)):
        if args.replay:
            with (args.out / (key+".csv")).open(newline="",encoding="utf8") as file:
                saved=list(csv.DictReader(file))
            subset=[d for d in saved if int(d["seed"]) in args.seeds]
            assert [{k:str(v) for k,v in d.items()} for d in rows]==subset, key
            print("replay matches",key)
        else:
            save(args.out/(key+".csv"),rows)
    print("wall seconds",round(time.perf_counter()-start,2))


if __name__=="__main__":
    main()
