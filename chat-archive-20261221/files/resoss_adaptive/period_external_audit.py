"""Read-only external review of the frozen period experiment.

Default: validate seed schedule, caches, model metadata and independent NumPy
predictions for all files committed at startup. Add --torch on laplace01 for
a CPU-only reconstruction of the float32 training forward. --risk recomputes
every local risk from held-out features. --complete requires every archive.
Only stdout is used. No training or archive-writing procedure is called.
"""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"
CASES = [(m,u) for u in range(24) for m in (1,2,3)]
SCALE = np.array([[1.5,3.4],[1.8,5.5],[2.1,8.]])
SIZE = (256,128,64)
DIRECT = ("path","hybrid","global","smooth")
INFO = ("path","hybrid","local","global","shift","smooth","fast","average","coarse","coarse_shift")
SIM = ("paired","paired_third","independent")
NEURAL = DIRECT+tuple(s+"_info" for s in INFO)+SIM+tuple(s+"_ce" for s in SIM)+("smooth_skip","paired_skip_ce")
ALL = NEURAL+("analytic","radial","ridge_smooth","ridge_paired")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def base(m,u):
    return 1500000000+10000000*m+100000*u


def file(key,m,u):
    folder = {"fit":"cache","risk":"cache","network":"models","stats":"scores"}[key]
    return ROOT/("period_"+folder)/f"{key}_{m}_{u}.npz"


def read(key,m,u):
    data = {}
    with np.load(file(key,m,u),allow_pickle=False) as archive:
        for label,value in archive.items():
            if "__" in label:
                model,field = label.split("__")
                data.setdefault(model,{})[field]=value
            else:
                data[label]=value
    return data


def snapshot():
    # The producers atomically rename *.tmp.npz to *.npz.
    return {key:{c for c in CASES if file(key,*c).is_file()} for key in ("fit","risk","network","stats")}


def seeds():
    roles = {}
    calls = Counter()
    def add(key,offset,number):
        for s in range(offset,offset+number):
            require(s not in roles,("source collision",s,roles.get(s),key))
            roles[s] = key
    shared_splits = 0
    sampled=Counter()
    for m,u in CASES:
        b = base(m,u)
        size = SIZE[m-1]
        add("train",b,8)
        add("initialization_and_batches",b+500,1)
        add("order",b+501,1)
        add("risk",b+1000,32)
        add("random_signs",b+9000,1)
        calls.update(train=2048,risk=8192)
        for n in (2048,682):
            indices=np.random.default_rng(b+500).integers(n,size=(320,128))
            sampled[str(n)] += int(np.unique(indices).size)
        for role,offset,count,length in (("null",3000,799,size),("mixed",5000,400,size),
                                         ("positive",7000,400,24)):
            # Replay the physical partition including partial final batches.
            batches = []
            block = 32 if length == 24 else 16
            for j in range(0,count,block):
                require(j*length%256 == 0, (role,m,u,j))
                n = min(block,count-j)*length
                for k in range(0,n,256):
                    batches.append((b+offset+(j*length+k)//256,min(n-k,256)))
            reference = [(b+offset+k//256,min(count*length-k,256)) for k in range(0,count*length,256)]
            require(batches==reference,("bad pack",role,m,u))
            add(role,b+offset,len(batches))
            calls[role] += count*length
        shared_splits += int(399*size%256 != 0)
    return {"distinct":len(roles),"collisions":0,"seed_counts":dict(Counter(roles.values())),
            "records":dict(calls),"null_boundaries_inside_draw":shared_splits,
            "unique_sample_indices":dict(sampled)}


def sources():
    results = {}
    for part in ("train","risk"):
        name = ROOT/f"period_{part}_sources.json"
        if name.exists():
            bank=json.loads(name.read_text(encoding="utf8"))
            for stem, expected in bank.items():
                actual=hashlib.sha256((HERE/f"period_{stem}.py").read_bytes()).hexdigest()
                require(actual==expected,("source changed",stem,part))
            results[part]=len(bank)
    return results


def specification(name):
    core = name.replace("_skip","")
    if core.endswith("_ce"):
        key,obj = core[:-3],"cross_entropy"
    elif core.endswith("_info"):
        key,obj = core[:-5],"information"
    else:
        key,obj = core,"regression"
    count = 682 if key in ("independent","paired_third") else 2048
    first = 1364 if key=="independent" else 0
    src = "avg" if key=="average" else ("cheap" if key.startswith("coarse") else "y")
    return key,obj,count,slice(first,first+count),src


def normalization(x,chosen):
    a,b = x["even"][chosen], x["odd"][chosen]
    return {"mean":a.mean(0),"sd":np.clip(a.std(0),.001,None),
            "width":np.sqrt(np.mean(b*b,axis=0)+.000001)}


def inputs(x,w):
    a = x["odd"]/w["width"]
    b = (x["even"]-w["mean"])/w["sd"]
    return np.clip(a,-5.,5.),np.clip(b,-5.,5.)


def head(z,w):
    for j in range(3):
        z = z@w[f"w{j}"].astype(float).T+w[f"b{j}"]
        if j<2:
            # Independent identity for SiLU(x)=x sigmoid(x).
            z = (.5*z)*(1.+np.tanh(.5*z))
    return z


def numpy_one(x,w):
    a,b = inputs(x,w)
    plus = head(np.concatenate([a,b],axis=1),w)
    minus = head(np.concatenate([-a,b],axis=1),w)
    direct = .5*(plus+minus*np.array([-1.,1.]))*w["scale"]
    anchor = float(w["correction"])*x["analytic"]
    out = direct+anchor
    if str(w["objective"])=="information":
        out[:,1] += direct[:,0]**2+2*anchor[:,0]*direct[:,0]
    return out


def numpy_all(x,bank):
    scores = [numpy_one(x,bank[k]) for k in NEURAL]
    scores += [x["analytic"],x["radial"]]
    f1 = inputs(x,bank["r1"])[0]
    f2 = inputs(x,bank["r2"])[1]
    for key in ("smooth","paired"):
        scores.append(np.column_stack([f1@bank["r1"][key],f2@bank["r2"][key]]))
    return np.stack(scores,axis=1)


def torch_one(x,w):
    """Fresh CPU float32 forward, using functional operations, no optimizer."""
    import torch
    from torch.nn import functional as F
    a,b = inputs(x,w)
    z = np.stack((np.column_stack([a,b]), np.column_stack([-a,b])),axis=1)
    with torch.inference_mode():
        h = torch.from_numpy(z.astype(np.float32))
        for i in range(3):
            h=F.linear(h,torch.from_numpy(w[f"w{i}"]),torch.from_numpy(w[f"b{i}"]))
            if i<2:
                h=F.silu(h)
        odd=.5*(h[:,0,0]-h[:,1,0])
        even=.5*(h[:,0,1]+h[:,1,1])
        raw=torch.stack([odd,even],dim=1)
        anchored=x["analytic"]*float(w["correction"])
        raw += torch.tensor(anchored/w["scale"],dtype=raw.dtype)
        out=raw.numpy()*w["scale"]
        if str(w["objective"])=="information":
            out[:,1] += out[:,0]**2-anchored[:,0]**2
    return out


def section(x,start,stop):
    return {k:v[start:stop] for k,v in x.items()}


def validate_cache(m,u,data,kind,results):
    n = 2048 if kind=="fit" else 8192
    require(int(data["seed"])==base(m,u),(m,u,kind,"root seed"))
    sets = ["y","p","n","avg","cheap"] if kind=="fit" else ["y"]
    for src in sets:
        for f,width in (("odd",21),("even",36),("analytic",2),("radial",2)):
            arr=data[src][f]
            require(arr.shape==(n,width) and np.isfinite(arr).all(),(m,u,src,f))
    require(data["smooth"].shape==(n,2) and np.isfinite(data["smooth"]).all(),(m,u,"smooth"))
    if kind=="fit":
        for f in ["local","bar","shift","coarse","coarse_shift","fast"]:
            require(data[f].shape==(n,2) and np.isfinite(data[f]).all(),(m,u,f))
        for f in ("global1","global2"):
            require(data[f].shape==(n,) and np.isfinite(data[f]).all(),(m,u,f))
        raw=data["values"]
        require(raw.shape==(n,8,2) and np.isnan(raw[:,6,1]).all() and
                np.count_nonzero(np.isfinite(raw))==15*n,(m,u,"path labels"))
        require(np.array_equal(raw[:,4,0],raw[:,5,0]),(m,u,"hybrid mismatch"))
        maxerr=np.max(abs(data["smooth"][:,0]-data["fast"][:,0]))
        require(maxerr<1.e-8,(m,u,"fast mismatch"))
        results["fast_first_abs"]=max(results["fast_first_abs"],maxerr)


def verify(actual, reference, name, result, tol=1.e-10):
    require(np.shape(actual)==np.shape(reference),(name,"shape"))
    discrepancy=np.max(np.abs(actual-reference)/(1.+np.abs(reference)))
    require(discrepancy < tol,(name,float(discrepancy),tol))
    result[name]=max(float(discrepancy),result[name])


def validate_model(m,u,model,data,results,torch_check,signatures):
    from period_model import scores
    require((int(model["m"]),int(model["u"]))==(m,u),(m,u,"model key"))
    require(int(model["seed"])==base(m,u)+500 and
            np.array_equal(model["counts"],[2048,12]),(m,u,"model seed"))
    x=section(data["y"],0,96)
    truth=numpy_all(x,model)
    verify(scores(x,model),truth,"numpy_forward",results)
    flip={"odd":-x["odd"],"even":x["even"]}
    for k in ("analytic","radial"):
        flip[k]=x[k]*np.array([-1.,1.])
    verify(scores(flip,model),truth*np.array([-1.,1.]),"odd_even",results)
    for name in NEURAL:
        w=model[name]
        key,obj,count,sel,src=specification(name)
        recipe={"m":m,"key":key,"objective":obj,"count":count,"seed":base(m,u)+500,
                "steps":320,"theta":.25,"fair":1,"device":"cpu","width_hidden":32,"bs":128,
                "lr":.003,"wd":.05,"correction":float("_skip" in name)}
        for field,expected in recipe.items():
            require(w[field].item()==expected,(m,u,name,field,expected,w[field].item()))
        require(np.array_equal(w['scale'],SCALE[m-1]),(m,u,name,"scale"))
        require(float(w['fit_time'])>0. and 0.<=float(w["check"])<5.e-5,(m,u,name,"model diagnostics"))
        for field,expected in normalization(data[src],sel).items():
            verify(w[field],expected,"fit_norm",results)
        fingerprint=hashlib.sha256()
        for j,shape in enumerate([(32,57),(32,32),(2,32)]):
            for f,sz in [("w",shape),("b",shape[:1])]:
                p=w[f+str(j)]
                require(p.shape==sz and p.dtype==np.float32 and np.isfinite(p).all(),(m,u,name,f,j))
                fingerprint.update(p.tobytes())
        signatures.add(fingerprint.digest())
        results["export_check"]=max(float(w["check"]),results["export_check"])
        if torch_check:
            sample=section(data[src],0,96)
            v=torch_one(sample,w)
            z=numpy_one(sample,w)
            relative=float(np.max(abs(v-z))/(1.+np.max(abs(v))))
            delta=abs(relative-float(w["check"]))
            require(relative<5.e-5,(m,u,name,"torch",relative))
            results["torch_max_relative"]=max(relative,results["torch_max_relative"])
            results["torch_archived_gap"]=max(delta,results["torch_archived_gap"])
            results["torch_max_absolute"]=max(float(np.max(abs(v-z))),results["torch_max_absolute"])
    stats=normalization(data["y"],slice(None))
    for i in range(2):
        r=model["r"+str(i+1)]
        require(str(r["arch"])=="ridge" and int(r["order"])==i+1 and float(r["ridge"])==.03,
                (m,u,"ridge config",i+1))
        for field,expected in stats.items():
            verify(r[field],expected,"ridge_norm",results)
        f,p,n=(inputs(data[s],stats)[i] for s in ("y","p","n"))
        M=f.T@f/2048.+.03*np.eye(f.shape[1])
        target=(p-n)/.5 if i==0 else (p+n-2.*f)/.0625
        for field,b in (("paired",target.mean(axis=0)),("smooth",f.T@data["smooth"][:,i]/2048.)):
            # Test normal equations without repeating the original solver.
            verify(M@r[field],b,"ridge_residual",results)


def validate_stats(m,u,out,results):
    require(int(out["seed"])==base(m,u) and int(out["u"])==u and int(out["m"])==m,(m,u,"score key"))
    require(tuple(out["names"])==ALL,(m,u,"model order"))
    require(int(out["records"])==1199*SIZE[m-1]+400*24 and float(out["time_physical"])>0,(m,u,"records"))
    count=np.random.default_rng(base(m,u)+9000).integers(0,2,400*SIZE[m-1]).sum()
    require(int(out["sign_count"])==int(count),(m,u,"sign counts"))
    for k,n in (("cal",399),("null",400),("alt",400)):
        require(out[k].shape==(n,len(ALL),4) and np.isfinite(out[k]).all(),(m,u,k))
    if "risk" in out:
        for k in ("risk","risk_moment","prediction","cross","mean","label_moment"):
            shape=(2,) if k=="label_moment" else (len(ALL),2)
            require(out[k].shape==shape and np.isfinite(out[k]).all(),(m,u,k))
        verify(out["risk"],(out["prediction"]-2*out["cross"])/(SCALE[m-1]**2),"risk_identity",results)
        require(np.min(out["risk_moment"]-out["risk"]**2)>-1.e-8,(m,u,"risk moments"))


def recompute_risk(m,u,model,data,out,results):
    f=numpy_all(data["y"],model)
    t=data["smooth"][:,None,:]
    r=f*(f-2*t)/SCALE[m-1]**2
    for k,q in (("risk",r),("risk_moment",r**2),("mean",f),("prediction",f**2),
                ("cross",f*t),("label_moment",t[:,0]**2)):
        verify(out[k],q.mean(axis=0),"risk_replay",results,2.e-9)


def check(full=False,torch_check=False,risk_check=False):
    found=snapshot()
    if full:
        require(all(len(v)==len(CASES) for v in found.values()),"incomplete archives")
    summary={"sources":sources(),"seeds":seeds(),"archives":{k:len(v) for k,v in found.items()}}
    errors=defaultdict(float)
    details=Counter()
    fingerprints=[]
    signatures=set()
    if torch_check:
        np.linalg.solve(np.eye(1),np.ones(1))
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        summary["torch"]=str(torch.__version__)
    for m,u in CASES:
        data={}
        for key in ("fit","risk"):
            if (m,u) in found[key]:
                d=data[key]=read(key,m,u)
                validate_cache(m,u,d,key,errors)
                # Exact duplicates would share the first four float64 odd features.
                a=np.ascontiguousarray(d["y"]["odd"][:,:4],dtype=np.float64)
                fingerprints.append(a.view("V32").reshape(-1))
        if (m,u) in found["network"]:
            model=read("network",m,u)
            require("fit" in data,(m,u,"missing fit"))
            validate_model(m,u,model,data["fit"],errors,torch_check,signatures)
            details["networks"]+=len(NEURAL)
        if (m,u) in found["stats"]:
            out=read("stats",m,u)
            validate_stats(m,u,out,errors)
            if "risk" in out:
                details["risk_saved"]+=1
                if risk_check:
                    require("risk" in data and (m,u) in found["network"],(m,u,"missing inputs"))
                    recompute_risk(m,u,model,data["risk"],out,errors)
                    details["risk_replayed"]+=1
    if fingerprints:
        f=np.concatenate(fingerprints)
        require(np.unique(f).size==f.size,"duplicate feature prefix in null train or risk records")
        details["distinct_train_risk_prefixes"]=f.size
    details["distinct_weights"]=len(signatures)
    if full:
        require(details["risk_saved"]==len(CASES),"missing risk summaries")
        require(summary["sources"]=={"train":10,"risk":10},"source manifests")
    return dict(**summary,checked=dict(details),maxima=dict(errors))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--torch",action="store_true")
    p.add_argument("--risk",action="store_true")
    p.add_argument("--complete",action="store_true")
    options=p.parse_args()
    print(json.dumps(check(options.complete,options.torch,options.risk),indent=2))
