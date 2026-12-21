"""Coupled checks of the fast/optimal-control L2 gap at fixed nonzero drive."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import numpy as np
import period_bounded as p
import period_tangent_bound as t

BASE=1614000000


def block(m,K,n,seed):
    data=t.draws(n,K,m,seed)
    theta=np.tile([0.,.8],n//2)*np.random.default_rng(seed+400000).choice([-1.,1.],size=n)
    y,s,peak=p.labels(data,m,theta)
    _,heat=t.generate(data,m,theta,mode="heat")
    _,shift=t.generate(data,m,theta,mode="smooth")
    x=np.stack([s["force"]-heat,s["force_clock"]-shift],axis=1)
    assert np.max(abs(x[::2,0]))<1.e-8
    d=np.column_stack([x[1::2,0]**2,x[::2,1]**2,x[1::2,1]**2])
    return d.mean(0),(peak>4).sum()


def run(m,K,n,B):
    first=BASE+m*500000+K*1000
    records=[block(m,K,n,first+b) for b in range(B)]
    v=np.stack([r[0] for r in records])
    z=np.sqrt(v.mean(0))
    se=v.std(0,ddof=1)/np.sqrt(B)/(2.*z)
    eps=.72/K
    norm=np.array([.8*eps**.5,eps**.25,eps**.25])
    print(m,K,"n-per-level",n*B//2,"exits",sum(z[1] for z in records),
          "RMS H.8 S0 S.8",np.round(z,6),"SE",np.round(se,6),"scaled",np.round(z/norm,5),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--blocks",type=int,default=32)
    parser.add_argument("--n",type=int,default=128)
    parser.add_argument("--K",type=int,nargs="+",default=[12,24,48,96])
    parser.add_argument("--m",type=int,nargs="+",default=[2,3])
    a=parser.parse_args()
    if a.n<2 or a.n%2 or not 2<=a.blocks<=499 or min(a.K)<1 or max(a.K)>220:
        raise ValueError("invalid setup")
    for m in a.m:
        for K in a.K:run(m,K,a.n,a.blocks)
