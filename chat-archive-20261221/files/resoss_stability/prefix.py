"""Fresh splits and prefixes with no validation or test feedback."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'resoss_function'))
import train as tr
import numpy as np
OUT=ROOT/'out'
def gen(task,r):
    (x,y),(xv,yv),(xt,yt)=tr.split(task,r)
    seed=86301900+task*100000+r*17
    U,V=tr.setup(x,y,np.random.default_rng(seed))
    rng=np.random.default_rng(seed+1)
    a,b=np.zeros_like(U),np.zeros_like(V)
    eta=(.06,.03,.003)[task]
    for t in range(tr.stepcount(task)//3+1):
        if t in (0,tr.stepcount(task)//3):
            key=f'{task}_{r}_{int(t>0)}'
            np.savez(OUT/f'pref_{key}.npz',x=x,y=y,xv=xv,yv=yv,xt=xt,yt=yt,U=U,V=V,a=a,b=b,task=task,r=r,t=t)
        j=rng.integers(len(x),size=16)
        h,_,_,d=tr.forward(task,x[j],y[j],U,V)
        gu,gv=tr.grad(x[j],h,d/16,V)
        a,b=.9*a-eta*gu,.9*b-eta*gv
        U+=a;V+=b
if __name__=='__main__':
    for task in range(3):
        for r in range(100,112):gen(task,r)
    print('saved 72 training states')
