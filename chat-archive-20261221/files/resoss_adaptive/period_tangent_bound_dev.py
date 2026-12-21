"""Common-trajectory bounded-model diagnostics at nonzero coupling."""
from period_tangent_dev import LEVELS,probe,_paired
import argparse
from time import perf_counter
import numpy as np
import period_bounded as p
import period_tangent_bound as t

BASE=1612200000
NAMES=("path","force","force_clock","heat","smooth","resonant","all")


def block(m,K,n,seed):
    d=t.draws(n,K,m,seed)
    theta=np.tile(np.array(LEVELS),n//4)
    theta*=np.random.default_rng(seed+50000).choice([-1.,1.],size=n)
    start=perf_counter()
    y,collect,peak=p.labels(d,m,theta)
    record=[perf_counter()-start]
    eng=[]
    for mode in NAMES[3:]:
        start=perf_counter()
        obs,r=t.diagnostics(d,m,theta,mode=mode)
        record.append(perf_counter()-start)
        assert np.max(abs(r["path"]-collect["path"]))<1.e-9
        assert np.max(abs(y-obs))<1.e-10
        assert np.max(r["norm_error"])<1.e-8
        assert np.max(r["constraint_error"])<1.e-8
        collect[mode]=r["score"]
        eng.append(r["energy"])
    e=np.column_stack(eng)
    assert np.max(e[:,-1]-e[:,:-1].min(1))<1.e-8
    step=1.e-4
    target=(probe(p.simulate(d,m,theta+step)[0],m)-probe(p.simulate(d,m,theta-step)[0],m))/(2.*step)
    lab=np.column_stack([collect[k] for k in NAMES])
    return lab,e,probe(y,m),target,peak,theta,1.e6*np.array(record)[None]/n


def run(m,K,n,B):
    block(m,K,8,BASE+m)
    rows=[block(m,K,n,BASE+100000*m+1000*K+j) for j in range(B)]
    lab,en,u,d,peak,theta,times=[np.concatenate(z,axis=0) for z in zip(*rows)]
    print("K m median-us (bounded, heat, smooth, resonant, all)",K,m,np.round(np.median(times,axis=0),2),flush=True)
    for a in LEVELS:
        where=np.abs(theta)==a
        L=lab[where]
        residual=L[:,:,None]*u[where,None,:]-d[where,None,:]
        z=np.abs(residual.mean(0))/np.maximum(1.e-12,residual.std(0,ddof=1)/np.sqrt(len(L)))
        print("theta",a,"n",len(L),"|q|>4",(peak[where]>4.).sum(),
              "smooth!=res",(abs(L[:,4]-L[:,5])>1.e-9).sum())
        print("  mse path/force/force_clock/heat/smooth/resonant/all",np.round(np.mean(L**2,axis=0),5))
        print("  energy H/S/R/A",np.round(en[where].mean(0),5),"max z",np.round(z.max(1),3))
        print("  ratio,se A/R, A/F, R/F",np.round(
              [_paired(L,j,k) for j,k in ((6,5),(6,2),(5,2))],5).ravel(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--blocks",type=int,default=64)
    parser.add_argument("--n",type=int,default=256)
    parser.add_argument("--K",type=int,default=12)
    parser.add_argument("--m",nargs="+",type=int,default=[1,2,3])
    args=parser.parse_args()
    if args.n%4 or args.n<8 or not 2<=args.blocks<500 or not 1<=args.K<=40:
        raise ValueError("unsupported dimensions")
    for m in args.m:run(m,args.K,args.n,args.blocks)
