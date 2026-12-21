"""Read-only posterior audit independent of the training and scoring modules.

Default: the first independent run for each frequency ratio, full held-out
records, all 35 methods. --short integrates posterior means only on the first
128 cases in the archive. --u 0 1 selects two repetitions for each ratio.
Only diagnostics are printed. No outcome ranking, training or file writes.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import hashlib
import json
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import ndtr,roots_legendre,logsumexp
from scipy.stats import kstest
import period_external_posterior_flow as flow

HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
MODEL="force_clock/prior3"
BASE=("fm","fm_large","path/time","force/time","force_clock/time","minimum/prior3","exp2",
      "exp2:force_clock","analytic")
OTHER=("path/avg3","force/prior3","force_clock/avg3","force_clock/prior0","force_clock/only",
       "minimum/time","tangent/prior3","tangent/time","exp2:path:global","exp2:force:global",
       "exp2:force_clock:global","exp2:minimum","exp4","exp4:force_clock","mdn","spline",
       "exp2_short","mdn_short","spline_short","fm_short","fm_long","fm_large_long",
       "exp2_large","spline_large","mdn_large")
NAMES=(MODEL,)+BASE[:-1]+OTHER+("analytic",)


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def discrepancy(actual,expected,k,errors,limit=1.e-8):
    require(np.shape(actual)==np.shape(expected),(k,np.shape(actual),np.shape(expected)))
    gap=float(np.max(np.abs(actual-expected)))
    require(np.isfinite(gap) and gap<limit,(k,gap,limit))
    errors[k]=max(gap,errors[k])


def rootseed(m,u):
    return 1640000000+10**7*m+10**5*u


def manifests():
    hashes=json.loads((ROOT/"posterior_bound_sources.json").read_text(encoding="utf8"))
    require(len(hashes)==9,"source count")
    for stem,digest in hashes.items():
        require(hashlib.sha256((HERE/(stem+".py")).read_bytes()).hexdigest()==digest,stem)
    seeds=set()
    batches=defaultdict(list)
    for m in (1,2,3):
        for u in range(24):
            base=rootseed(m,u)
            for j in [*range(5000,5003),*(d+i for d in (0,1000,20000,21000) for i in range(32))]:
                require(base+j not in seeds,("overlap",base+j))
                seeds.add(base+j)
            for n,steps in ((2048,320),(8192,320),(8192,640)):
                ids=np.random.default_rng(base+5001).integers(n,size=(steps,128))
                batches[str((n,steps))].append(np.unique(ids).size)
    return {"hashes":len(hashes),"seed_roles":len(seeds),
            "records_drawn_per_training":{k:[int(min(v)),int(max(v))] for k,v in batches.items()}}


def unpack(kind,m,u):
    f="bound" if kind=="cache" else "b"
    path=ROOT/("posterior_"+kind)/f"{f}_{m}_{u}.npz"
    d={}
    with np.load(path,allow_pickle=False) as z:
        for name,value in z.items():
            if "__" in name:
                prefix,key=name.split("__")
                d.setdefault(prefix,{})[key]=value
            else:
                d[name]=value
    require(int(d["m"])==m and int(d["u"])==u,(kind,m,u,"index"))
    require(int(d["seed"])==rootseed(m,u)+(5000 if kind=="models" else 0),(kind,m,u,"seed"))
    return d


def verify_data(m,u,cache,stat,errors):
    peaks=[]
    chunks=[]
    for part,off in (("train",0),("test",20000)):
        d=cache[part]
        for k,x in d.items():
            require(np.isfinite(x).all(),(part,k))
        z=np.concatenate([np.random.default_rng(rootseed(m,u)+off+1000+i).normal(size=256) for i in range(32)])
        discrepancy(d["z"],z,"z_draws",errors)
        discrepancy(d["theta"],.8*(2.*ndtr(z)-1.),"prior",errors)
        discrepancy(d["jac"],1.6*np.exp(-z*z/2.)/np.sqrt(2.*np.pi),"prior_gradient",errors)
        require(d["y_odd"].shape==(8192,21) and d["y_even"].shape==(8192,36),"features")
        chunks.append(np.ascontiguousarray(d["y_odd"][:,:4]).view("V32"))
        if off==0:
            for k in ("path","force","force_clock","minimum","energy","tangent"):
                require(d[k].shape==(2048,),k)
            require(np.min(d["energy"])>0.,"prior energy")
            discrepancy(d["force_clock"]-d["force"],d["clock"]-d["path"],"clock_additivity",errors)
            peaks.append([d["peak"][:2048].max(),np.count_nonzero(d["peak"][:2048]>4.)])
        else:
            require(not ({"force","path","minimum","tangent","energy"}&d.keys()),"test supervision")
        peaks.append([d["peak"].max(),np.count_nonzero(d["peak"]>4.)])
    require(np.unique(np.concatenate(chunks)).size==16384,"duplicate train/test feature prefix")
    discrepancy(stat["peak"],np.array(peaks),"peak",errors)
    discrepancy(stat["z"],cache["test"]["z"][:128],"checked_z",errors)


def spec(name):
    key=name.split("_short")[0].split("_large")[0].split("_long")[0]
    n=8192 if "_large" in name else 2048
    steps=640 if "_long" in name else (140 if "_short" in name else 320)
    cap=12. if key.startswith("exp") else 0.
    width={"spline":25,"mdn":9}.get(key,8)
    if cap:
        width=int(key[3])
    return key,n,steps,cap,width


def validate(cfg,name,m,u,data,errors):
    key,n,steps,cap,dim=spec(name)
    settings=dict(method=key,n=n,steps=steps,cap=cap,amp=.8,m=m,seed=rootseed(m,u)+5000,
                  bs=128,lr=.003,wd=.05,width_hidden=32)
    for k,z in settings.items():
        require(cfg[k].item()==z,(m,u,name,k))
    for j,shape in enumerate(((32,57),(32,32),(dim,32))):
        w=cfg[f"w{j}"];b=cfg[f"b{j}"]
        require(w.shape==shape and b.shape==shape[:1] and w.dtype==b.dtype==np.float32,(name,j))
        require(np.isfinite(w).all() and np.isfinite(b).all(),(name,j,"finite"))
    a=data["y_odd"][:n];b=data["y_even"][:n]
    discrepancy(cfg["width"],np.sqrt(np.mean(a*a,axis=0)+1.e-6),"norm",errors)
    discrepancy(cfg["mean"],b.mean(axis=0),"norm",errors)
    discrepancy(cfg["sd"],np.clip(b.std(axis=0),.001,None),"norm",errors)
    require(float(cfg["seconds"])>0. and 0.<=float(cfg["check"])<5.e-5,(m,u,name,"metadata"))
    errors["archived_export_gap"]=max(errors["archived_export_gap"],float(cfg["check"]))


def coefficients(data,cfg):
    if cfg is None:
        return np.column_stack([data["y_odd"][:,5:7],data["y_even"][:,5:7],data["y_even"][:,8]])
    key=str(cfg["method"])
    z1=np.clip(data["y_odd"]/cfg["width"],-5.,5.)
    z2=np.clip((data["y_even"]-cfg["mean"])/cfg["sd"],-5.,5.)
    def run(x):
        p=np.column_stack([x,z2])
        for j in range(3):
            p=p@cfg[f"w{j}"].T+cfg[f"b{j}"]
            if j<2:
                p=.5*p*(1.+np.tanh(.5*p))
        return p
    pos,neg=run(z1),run(-z1)
    if key.startswith("exp"):
        neg[:,::2]*=-1.
    elif key=="mdn":
        neg=neg.reshape(-1,3,3)[:,:,::-1].copy()
        neg[:,1]*=-1.
        neg=neg.reshape(-1,9)
    elif key=="spline":
        neg=np.column_stack([t[:,::-1] for t in np.split(neg,[8,16],axis=1)])
    else:
        neg[:,[0,1,4,5]]*=-1.
    c=.5*(pos+neg)
    if key.startswith("exp"):
        c=12.*np.tanh(c/12.)
    return c


def gate_target(x,v,a,s,L,energy,degree):
    # Exact surrogate integrals from raw Gaussian moments, avoiding the
    # experiment's Gauss-Hermite nodes and normalized-basis recurrence.
    d=1.+2.*s*s
    mass=.8**2*(2./np.pi)*s*s*energy*np.exp(-(a*x)**2/d)/np.sqrt(d)
    if not degree:
        b=1./(1.+mass)
        return (1.-b)*v+s*b*L
    require(degree==3,"only degree 0/3 in the protocol")
    mu=-2.*s*a*x/d
    moments=[np.ones_like(mu),mu]
    for j in range(2,7):
        moments.append(mu*moments[-1]+(j-1)*moments[-2]/d)
    vander=np.stack(moments,axis=-1)[...,np.add.outer(np.arange(4),np.arange(4))]
    H=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.],[-1.,0.,1.,0.],[0.,-3.,0.,1.]])
    H/=np.sqrt(np.array([1.,1.,2.,6.]))[:,None]
    Q=mass[...,None,None]*(H@vander@H.T)+np.diag(np.arange(1.,5.))
    rhs=np.zeros_like(Q[...,:1]);rhs[...,0,0]=1.
    c=np.linalg.solve(Q,rhs)[...,0]@H
    p,q,r,t=np.moveaxis(c,-1,0)
    gate=p+v*(q+v*(r+v*t))
    derivative=np.where((gate>0)&(gate<1.),q+2*r*v+3*t*v*v,0.)
    gate=np.clip(gate,0.,1.)
    return (1.-gate)*v+derivative+s*gate*L


def targets(cfg,data,errors):
    method=str(cfg["method"])
    gen=np.random.default_rng(int(cfg["seed"])+1)
    size=(int(cfg["steps"]),128)
    i=gen.integers(int(cfg["n"]),size=size)
    z=data["z"][i]
    eta=gen.standard_normal(size)
    t=gen.random(size)*(np.pi/2.)
    a,s=np.sin(t),np.cos(t)
    x,v=a*z+s*eta,s*z-a*eta
    y=v
    if method!="fm":
        lab,mode=method.split("/")
        h=data[lab];L=h[i]
        if mode=="only":
            y=s*L
        elif mode=="time":
            moments=np.sum((h*h).reshape(-1,4),axis=0)
            other=(moments.sum()-moments)/(len(h)*.75)
            weight=1./(1.+s*s*other[i%4])
            y=v+weight*(s*L-v)
        else:
            if mode.startswith("avg"):
                total=np.sum((h*h).reshape(-1,4),axis=0)
                q=(total.sum()-total)/(len(h)*.75)
                energy=q[i%4]*np.sqrt(3.)*np.pi/(2.*.8**2)
            else:
                energy=data["energy"][i]
            y=gate_target(x,v,a,s,L,energy,int(mode[-1]))
    discrepancy(np.mean(y*y),cfg["target_moment"],"target_moment",errors)
    discrepancy(np.abs(y).max(),cfg["target_peak"],"target_peak",errors)

@lru_cache(None)
def rule(n):
    x,w=roots_legendre(n)
    return x,.5*w


def direct(z,c,key,degree=128):
    X,W=rule(degree)
    def energy(u):
        if key=="analytic":
            theta=.8*u
            prob=np.clip(c[:,4:5],1.e-12,1.-1.e-12)
            first=theta*c[:,0:1]-.5*theta**2*c[:,2:3]+np.log1p(-prob)
            second=theta*c[:,1:2]-.5*theta**2*c[:,3:4]+np.log(prob)
            return np.logaddexp(first,second)
        value=c[:,0:1]*u+c[:,1:2]*(3.*u*u-1.)/2.
        if c.shape[1]==4:
            value+=c[:,2:3]*(5.*u**3-3.*u)/2.+c[:,3:4]*(35.*u**4-30.*u*u+3.)/8.
        return value
    p=ndtr(z)[:,None]
    b=energy(X[None,:])
    Z=logsumexp(b,b=W,axis=1)
    obs=energy(2.*p-1.)[:,0]-Z
    cdf=p[:,0]*np.exp(logsumexp(energy(p*(X+1.)-1.),b=W,axis=1)-Z)
    mean=.8*np.sum(np.exp(b-Z[:,None])*(X*W),axis=1)
    return np.column_stack([obs,cdf,mean])


def mixture(z,c):
    a,b,d=np.split(c,3,axis=1)
    sigma=np.exp(2.5*np.tanh(.4*d))
    prob=np.exp(a-logsumexp(a,axis=1,keepdims=True))
    u=(z[:,None]-b)/sigma
    ratio=np.sum(prob/sigma*np.exp(.5*(z[:,None]**2-u*u)),axis=1)
    F=(prob*ndtr(u)).sum(axis=1)
    mean=.8*(2.*np.sum(prob*ndtr(b/np.hypot(sigma,1.)),axis=1)-1.)
    return np.column_stack([np.log(ratio),F,mean])


def spline(z,c,nodes=20):
    def widths(v):
        return .003+.976*np.exp(v-logsumexp(v,axis=1,keepdims=True))
    w=widths(c[:,:8]);h=widths(c[:,8:16])
    d=.01+np.log1p(np.expm1(.99)*np.exp(c[:,16:]))
    grid=ndtr(z)
    response=np.zeros(len(z),dtype=complex)
    base=np.zeros(len(z))
    lower=np.zeros(len(z))
    X,W=rule(nodes)
    area=np.zeros(len(z))
    for k in range(8):
        high=lower+w[:,k]
        inside=(grid>=lower)&((k==7)|(grid<high))
        u=h[:,k]/w[:,k]
        p=d[:,k];q=d[:,k+1]
        def point(t):
            return base+h[:,k]*(u*t**2+p*t*(1.-t))/(u+(p+q-2.*u)*t*(1.-t))
        selected=(grid+1.e-22j-lower)/w[:,k]
        response[inside]=point(selected)[inside]
        integral=(point(.5*(1.+X[:,None]))*W[:,None]).sum(axis=0)
        area+=w[:,k]*integral
        lower=high
        base+=h[:,k]
    return np.column_stack([np.log(response.imag/1.e-22),response.real,.8*(1.-2.*area)])


def independent_values(z,c,key,short,errors):
    if key=="mdn":
        return mixture(z,c)
    if key=="spline":
        v=spline(z,c)
        alt=spline(z[:128],c[:128],56)
        discrepancy(v[:128,2],alt[:,2],"spline_mean_20vs56",errors,.1)
        return v
    if key.startswith("exp") or key=="analytic":
        v=direct(z,c,key,64)
        fine=direct(z,c,key,128)
        tag="analytic" if key=="analytic" else key.split(":")[0]
        discrepancy(v[:,0],fine[:,0],tag+"_gain_64vs128",errors,.1)
        discrepancy(v[:,1:],fine[:,1:],tag+"_cdf_mean_64vs128",errors,.1)
        if key.startswith("exp"):
            alt=direct(z,c,key,32)
            discrepancy(alt[:,0],fine[:,0],tag+"_normalizer_32vs128",errors,.1)
        return v
    L=flow.lipschitz(c)
    errors["largest_L"]=max(errors["largest_L"],float(L.max()))
    require(flow.positivity(float(L.max()))>0.,"global inverse positivity")
    v=flow.values(z,c)
    sample=np.unique(np.r_[0:128,np.argsort(L)[-8:],np.argsort(np.abs(z))[-8:]])
    alt=flow.reference(z[sample],c[sample])
    discrepancy(v[sample,0],alt[:,0],"gain_RK24_vs_DOP853",errors,.1)
    discrepancy(v[:128,0].mean(),alt[:128,0].mean(),"gain_first128_mean_RK24_vs_DOP853",errors,.1)
    discrepancy(v[sample,1],alt[:,1],"pit_RK24_vs_DOP853",errors,.1)
    fine=flow.values(z[sample],c[sample],96)
    discrepancy(fine[:,0],alt[:,0],"gain_RK96_vs_DOP853",errors,.1)
    nr=128 if short else len(z)
    pred=np.full(len(z),np.nan)
    pred[:nr]=flow.mean(c[:nr])
    xc=c[sample]
    direct_mean=flow.cdf_mean(xc)
    verify_mean=flow.cdf_mean(xc,degree=320)
    # Resolve sharp inverse-CDF transitions by doubling the quadrature
    # order on difficult rows. The final residual is a convergence check.
    pending=np.abs(direct_mean-verify_mean)
    for degree in (640,1280,2560):
        ids=np.where(pending>1.e-10)[0]
        if not len(ids):
            break
        high=flow.cdf_mean(xc[ids],degree=degree)
        pending[ids]=np.abs(verify_mean[ids]-high)
        verify_mean[ids]=high
    discrepancy(pending.max(),0.,"inverse_mean_final_refinement",errors,1.e-9)
    discrepancy(flow.mean(xc),verify_mean,"mean_GH24_vs_inverse",errors,.1)
    high=flow.mean(xc,degree=96)
    discrepancy(high,verify_mean,"mean_GH96_vs_inverse",errors,.1)
    return np.column_stack([v,pred])


def verify_summary(test,w,nets,short,errors,counts):
    y=test["theta"]
    z=test["z"]
    raw=[]
    require(tuple(w["names"])==NAMES,"saved model sequence")
    require(w["stat"].shape==(len(NAMES),9) and w["check"].shape==(len(NAMES),128,3),"metric shape")
    for j,name in enumerate(NAMES):
        cfg=nets[j] if name!="analytic" else None
        key="analytic" if cfg is None else str(cfg["method"])
        c=coefficients(test,cfg)
        val=independent_values(z,c,key,short,errors)
        for col,target in enumerate(("gain","pit","mean")):
            discrepancy(val[:128,col],w["check"][j,:,col],"saved_"+target,errors)
        x,F,mu=val.T
        summary=[np.mean(x),np.sqrt(np.sum((x-x.mean())**2)/(len(x)-1)),x.min(),
                 np.mean((F>=.05)&(F<=.95)),np.mean(F),np.var(F),kstest(F,"uniform").statistic]
        if np.isfinite(mu).all():
            summary.extend([np.mean((mu-y)**2),np.mean(np.abs(mu-y))])
        discrepancy(np.asarray(summary),w["stat"][j,:len(summary)],"metrics",errors)
        counts["metric_entries"]+=len(summary)
        counts["checked_cases"]+=1
        if key=="fm" or "/" in key:
            counts["positive_flow_maps"]+=len(z)
        raw.append(x)
    gain=np.stack(raw,axis=1)
    centered=gain-gain.mean(axis=0)
    discrepancy(centered.T@centered/(len(gain)-1),w["cov"],"covariance",errors)


def audit(m,u,short,errors,counts):
    cache=unpack("cache",m,u)
    nets=unpack("models",m,u)
    stat=unpack("scores",m,u)
    verify_data(m,u,cache,stat,errors)
    require(tuple(nets["names"])==NAMES[:-1],"network table")
    indexed=[]
    for j,name in enumerate(NAMES[:-1]):
        cfg=nets["net"+str(j)]
        validate(cfg,name,m,u,cache["train"],errors)
        if str(cfg["method"])=="fm" or "/" in str(cfg["method"]):
            targets(cfg,cache["train"],errors)
            counts["flow_training_replays"]+=1
        indexed.append(cfg)
    verify_summary(cache["test"],stat,indexed,short,errors,counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--short",action="store_true")
    p.add_argument("--u",nargs="+",type=int,default=[0])
    p.add_argument("--m",nargs="+",type=int,default=[1,2,3])
    args=p.parse_args()
    errors=defaultdict(float)
    counts=Counter()
    summary=manifests()
    for u in args.u:
        for m in args.m:
            audit(m,u,args.short,errors,counts)
            print("verified",m,u,flush=True)
    lower=flow.positivity(errors["largest_L"])
    print(json.dumps(dict(**summary,counts=dict(counts),max_abs_errors=dict(errors),
                          certified_min_step_derivative=lower),indent=2))


if __name__=="__main__":
    main()
