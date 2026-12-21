"""Paired confirmatory analysis. CPU only, reads the six saved runs."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t, binomtest

ROOT = Path(__file__).resolve().parent/"out"/"confirm"
SEEDS = tuple(range(1002,1008))
TARGET = np.array([1.16253690,1.15305655,1.36471562,-.16034147])
NAMES = ["U","W","early","mid","late"]


def save(name,rows):
    with (ROOT/(name+".csv")).open("w", encoding="utf8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(seed,arm,y):
    logs=[]
    for j in range(4):
        with np.load(ROOT/str(seed)/f"{arm}{j}.npz") as z:
            assert int(z["seed"])==seed and int(z["index"])==j
            q=z["logp"]
        assert q.shape==(3,2 if arm=="A" else 5,len(y),10)
        assert np.isfinite(q).all()
        np.testing.assert_allclose(logsumexp(q,axis=-1),0,atol=1.e-12)
        logs.append(q)
    # [sampler/history, independent future order, readout, image, class]
    logs=np.stack(logs,axis=1)
    return logs[...,np.arange(len(y)),y], (logs.argmax(-1)==y).mean(-1), logs


def gaps(x):
    # [histories, futures, windows, examples]. Do not mix initializations.
    h,p=x.shape[:2]
    r=-x.mean((0,1,3))
    m=-(logsumexp(x,axis=1)-np.log(p)).mean((0,2))
    pooled=-(logsumexp(x,axis=(0,1))-np.log(h*p)).mean(-1)
    v=np.stack([r-m,m-pooled,r-pooled])
    np.testing.assert_allclose(v[0]+v[1],v[2],rtol=0,atol=1e-14)
    assert np.all(v>=-1e-13)
    return v


def corrected(x):
    p=x.shape[1]
    g=gaps(x)
    minus=[gaps(np.delete(x,j,axis=1)) for j in range(p)]
    result=p*g-(p-1)*np.mean(minus,axis=0)
    np.testing.assert_allclose(result[0]+result[1],result[2],atol=1e-13)
    return g,result


def brier(logs):
    # Ancillary only. With paired future columns, centering over the history
    # dimension BEFORE the U-statistic includes their cross-history covariance.
    x=np.exp(logs[:,:,:2])
    centered=x-x.mean(0,keepdims=True)
    p=x.shape[1]
    within=x.var(axis=1,ddof=1).sum(-1).mean((0,2))
    between=(centered.mean(axis=1)**2-centered.var(axis=1,ddof=1)/p).sum(-1).mean((0,2))
    brute=sum((centered[:,a]*centered[:,b]).sum(-1).mean((0,2))
              for a in range(p) for b in range(p) if a!=b)/(p*(p-1))
    np.testing.assert_allclose(between,brute,atol=1e-15)
    return np.stack([within,between,within+between])


def safe_ratio(g):
    if min(g[:2])<=1e-13:
        return np.nan
    return g[1]/g[0]


def details(seed,arm,a,x,acc):
    # x shape [iq,window,sample] with iq denoting all paths in this cell.
    R=-x.mean(axis=(0,2))
    M=-(logsumexp(x,axis=0)-np.log(len(x))).mean(-1)
    G=R-M
    A=acc.mean(0)
    losses=-x.mean(-1)
    mids=(losses[:,3] < np.minimum(losses[:,2],losses[:,4])).sum() if len(R)==5 else None
    return dict(seed=seed, arm=arm, pool=a, paths=len(x), R_U=R[0],R_W=R[1],
                M_U=M[0],M_W=M[1],G_U=G[0],G_W=G[1],acc_U=A[0],acc_W=A[1],
                dR=R[1]-R[0], dM=M[1]-M[0],dG=G[1]-G[0],dacc=A[1]-A[0],
                wins=int((losses[:,1]<losses[:,0]).sum()),
                early=R[2] if len(R)==5 else None,mid=R[3] if len(R)==5 else None,
                late=R[4] if len(R)==5 else None,mid_wins=mids)


def analyze(seed,y):
    a,ac,_=read(seed,"A",y)
    rows=[]
    raw,adj=[],[]
    for k,p in enumerate([1,2,16]):
        gp,gj=corrected(a[k:k+1])
        raw.append(safe_ratio(gp[0]))
        adj.append(safe_ratio(gj[0]))
        row=details(seed,"A",p,a[k],ac[k])
        np.testing.assert_allclose(row["G_U"],gp[0,0],atol=1e-13)
        rows.append(row)
    x,acc,logp=read(seed,"B",y)
    gp,gj=corrected(x)
    sq=brier(logp)
    rows.append(details(seed,"B",1,x.reshape(-1,*x.shape[2:]),acc.reshape(-1,5)))
    vals=dict(seed=seed)
    for kind,rs in [("",raw),("_jk",adj)]:
        for k,p in enumerate([1,2,16]):
            vals[f"A{p}"+kind]=rs[k]
        vals["J"+kind]=np.log(rs[0]/rs[2])
    for kind,v in [("",gp),("_jk",gj),("_sq",sq)]:
        for k,part in enumerate(["within","between","all"]):
            name=part+kind
            vals[name]=safe_ratio(v[k])
            vals[name+"_U"]=v[k,0]
            vals[name+"_W"]=v[k,1]
            vals[name+"_diff"]=v[k,1]-v[k,0]
    return vals, rows


def stat(key, values, direction=0, logscale=False, target=None):
    x=np.array(values,float)
    assert len(x)==6
    transform=np.exp if logscale else lambda z:z
    z=np.log(x) if logscale else x
    mu=z.mean()
    se=z.std(ddof=1)/np.sqrt(6)
    l,u=mu+np.array([-1,1])*t.ppf(.975,5)*se
    side=mu-direction*t.ppf(.95,5)*se
    finite=np.isfinite(z).all()
    wins=int((z*direction>0).sum()) if direction and finite else None
    n=int(np.count_nonzero(z))
    sign=binomtest(wins,n,p=.5,alternative="greater").pvalue if wins is not None and n else None
    flag=bool(direction*side>0) if direction and finite else None
    error=None if target is None else (transform(mu)/target-1 if logscale else mu-target)
    return dict(key=key,estimate=transform(mu),lower=transform(l),upper=transform(u),
                one_sided=transform(side) if direction else None, pass_direction=flag,
                agreeing=wins, sign_p=sign,target=target, error=error,
                log_error=mu-np.log(target) if target is not None and logscale else None)


def main():
    meta=json.loads((ROOT/"config.json").read_text())
    assert tuple(meta["seeds"])==SEEDS and meta["pairs"]==4 and meta["histories"]==3
    assert (ROOT/"protocol.md").read_bytes()==(ROOT.parent.parent/"confirm_plan.md").read_bytes()
    with np.load(ROOT/"labels.npz") as d:
        y=d["y"]
    assert y.shape==(2000,)
    results,detail=[],[]
    for seed in SEEDS:
        row,more=analyze(seed,y)
        detail.extend(more)
        results.append(row)
    summary=[]
    for kind in ("","_jk"):
        for i,k in enumerate(["A1","A2","A16","J"]):
            name=k+kind
            summary.append(stat(name,[r[name] for r in results],-1 if k=="J" else 1,k!="J",TARGET[i]))
    for kind in ("","_jk","_sq"):
        for k,direction in [("within",1),("between",-1),("all",0)]:
            name=k+kind
            summary.append(stat(name,[r[name] for r in results],direction,True))
            summary.append(stat(name+"_diff",[r[name+"_diff"] for r in results]))
    for arm,p in [("A",1),("A",2),("A",16),("B",1)]:
        rows=[r for r in detail if r["arm"]==arm and r["pool"]==p]
        for label in ["dR","dM","dG","dacc","G_U","G_W"]:
            summary.append(stat(arm+str(p)+"_"+label,[r[label] for r in rows]))
        if arm=="B":
            for label in ["early","mid","late"]:
                summary.append(stat("B_"+label,[r[label] for r in rows]))
    save("seeds",results)
    save("details",detail)
    save("summary",summary)
    for row in summary:
        if row["key"] in ("A1","A2","A16","J","within","between","all","within_jk","between_jk"):
            print(row["key"]," ".join(f'{row[k]:.7g}' for k in ("estimate","lower","upper")),
                  row["pass_direction"],row["agreeing"],row["error"])
    print("A amplitude within tolerances", all(abs(r["error"])<=.05 for r in summary[:4]))
    print("Middle better than early & late",sum(r["mid_wins"] for r in detail if r["arm"]=="B"),"/72")


if __name__=="__main__":
    main()
