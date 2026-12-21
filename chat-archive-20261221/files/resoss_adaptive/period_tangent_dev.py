"""Label, energy and moment diagnostics, not a trained-model evaluation."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from time import perf_counter
import numpy as np
import period_core as p
import period_tangent as t
import period_flow as pf

BASE=1611000000
MODES=("heat","smooth","all")
LEVELS=(0.,.2,.5,.8)
NAMES=("path","flow","heat","smooth","all")


def probe(y,m):
    a,b=y[:,:,0],y[:,:,1]
    x=b*a.conj()**m
    pos=b[:,-1]*a[:,0].conj()**m
    neg=b[:,0]*a[:,-1].conj()**m
    s=np.column_stack([x.mean(1).real,x.mean(1).imag,x[:,-1].imag,
                       pos.imag,neg.imag,np.abs(a[:,-1])**2,
                       np.abs(b[:,-1])**2,pos.imag**2])
    return np.column_stack([np.ones(len(y)),np.tanh(.4*s)])


def block(m,K,n,seed):
    d=p.draws(n,K,m,seed)
    tvec=np.tile(np.array(LEVELS),n//len(LEVELS))
    tvec*=np.random.default_rng(seed+50000).choice([-1.,1.],size=n)
    ts={}
    time=perf_counter()
    y,base=pf.labels(d,m,tvec)
    ts["flow"]=perf_counter()-time
    out={}
    for mode in MODES:
        time=perf_counter()
        obs,ans=t.diagnostics(d,m,tvec,mode=mode)
        ts[mode]=perf_counter()-time
        assert np.max(np.abs(obs-y))<1.e-10
        assert np.max(np.abs(ans["path"]-base["path"]))<1.e-8
        if np.max(ans["norm_error"])>1.e-7 or np.max(ans["constraint_error"])>1.e-7:
            raise ArithmeticError("bad solve")
        out[mode]=ans
    if np.max(out["all"]["energy"]-np.minimum(out["smooth"]["energy"],out["heat"]["energy"]))>1.e-7:
        raise ArithmeticError("minimum norm violated")
    step=1.e-4
    target=(probe(p.physical(d,m,theta=tvec+step)[0],m)-probe(p.physical(d,m,theta=tvec-step)[0],m))/(2.*step)
    labels=np.column_stack([base["path"],base["flow"],*[out[mode]["score"] for mode in MODES]])
    energies=np.column_stack([out[mode]["energy"] for mode in MODES])
    return labels,energies,probe(y,m),target,np.array(list(ts.values()))*1.e6/n,tvec


def _ratio(values):
    # Last dimension includes path, flow, heat, smooth, all.
    mse=np.mean(values**2,axis=0)
    return mse[1:]/mse[0]


def _paired(values,j,k):
    x=values[:,j]**2;y=values[:,k]**2
    r=np.mean(x)/np.mean(y)
    return r,np.std(x-r*y,ddof=1)/(np.mean(y)*np.sqrt(len(y)))


def run(m,K,n,B):
    block(m,K,8,BASE+m)
    parts=[block(m,K,n,BASE+100000*m+1000*K+j) for j in range(B)]
    labels,energy,probes,targets,_,tvec=tuple(np.concatenate(z,axis=0) for z in zip(*parts))
    times=np.stack([z[4] for z in parts])
    print("m,K",m,K,"median us per record flow,heat,smooth,all",np.round(np.median(times,0),2))
    for a in LEVELS:
        inds=np.abs(tvec)==a
        x,e,u,d=labels[inds],energy[inds],probes[inds],targets[inds]
        L=x[:,:,None]*u[:,None,:]-d[:,None,:]
        mean=L.mean(0)
        std=L.std(0,ddof=1)/np.sqrt(len(x))
        z=np.abs(mean)/np.maximum(std,1.e-13)
        print("theta",a,"n",len(x),"energy H,S,A",np.round(e.mean(0),4),
              "MSE path,flow,H,S,A",np.round((x*x).mean(0),4))
        print("  MSE / path",np.round(_ratio(x),4),"max |z| all observables",np.round(z.max(1),3))
        print("  all/smooth, all/flow, smooth/flow (ratio,paired SE)",np.round(
             [_paired(x,j,k) for j,k in ((4,3),(4,1),(3,1))],4).ravel(),flush=True)
        # Pre-specified split. A weight depending only on the simulated
        # amplitude and independently selected pilot data preserves the mean.
        cut=len(x)//4
        pilot=x[:cut]
        dl=pilot[:,4]-pilot[:,1]
        alpha=np.clip(-(pilot[:,1]@dl)/(dl@dl),0.,1.)
        test=x[cut:]
        blend=test[:,1]+alpha*(test[:,4]-test[:,1])
        print("  pilot alpha on all",round(float(alpha),4),
              "independent MSE flow,all,blend",np.round([np.mean(z*z) for z in (test[:,1],test[:,4],blend)],4),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--blocks",type=int,default=64)
    parser.add_argument("--n",type=int,default=256)
    parser.add_argument("--K",type=int,default=12)
    parser.add_argument("--m",nargs="+",type=int,default=[1,2,3])
    args=parser.parse_args()
    if args.n%len(LEVELS) or args.n<8 or not 1<=args.blocks<500 or not 1<=args.K<=40:
        raise ValueError("unsupported diagnostic configuration")
    for m in args.m:run(m,args.K,args.n,args.blocks)
