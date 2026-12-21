"""Prespecified real-data screen. No temporal convolution sees future observations."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
import json,csv
from source import ROOT,source
from threadpoolctl import threadpool_limits
H=256
N=4096
P=64

def ridge(x,y):
    x=np.ascontiguousarray(x)
    gram=x.T@x
    return np.linalg.solve(gram+0.001*np.trace(gram)/P*np.eye(P),x.T@np.ascontiguousarray(y))

def models(a,c):
    a,c=a[6000:],c[6000:]
    coef=ridge(windows(a,P),c[P-1:])
    # Sample every eighth origin to keep training memory small.
    m=windows(c,P+H)[::8]
    ar=ridge(m[:,:P],m[:,P:])
    return coef,ar

def predict(a,past,bank):
    coef,ar=bank
    X=windows(a,P)
    n=len(past)-P+1
    y=past[P-1:]
    cut=n-1024
    b=ridge(X[:cut],y[:cut])
    z=X[cut:n]
    err=y[cut:]-z@coef
    d=z@(b-coef)
    g=float(np.clip((err@d)/(d@d+1.e-12),0,1))
    b=ridge(X[:n],y)
    fixed=X[n:]@coef
    local=X[n:]@b
    # Post-hoc diagnostics: local scalar transfer, recalibrated global FIR,
    # and an AR fitted on the same local history as the transfer filter.
    helper=X[:n,-1]
    simple=(helper@y)/(helper@helper+1.e-12)
    projected=X[:n]@coef
    scale=(projected@y)/(projected@projected+1.e-12)
    m=windows(past,P+H)[::4]
    ar_local=past[-P:]@ridge(m[:,:P],m[:,P:])
    return dict(self_AR=past[-P:]@ar,zero=fixed*0,fixed=fixed,local=local,
                blend=fixed+g*(local-fixed),scalar=X[n:,-1]*simple,
                rescaled=fixed*scale,local_AR=ar_local[:len(fixed)]),g

def run():
    data=source()
    bank=models(*data.pop(9))
    out=[]
    checks=0.
    for tid,(a,c) in data.items():
        for i in range(22):
            start=6000+4500*i
            end=start+N
            p,g=predict(a[start:end+H],c[start:end],bank)
            for h in (32,128,256):
                short,_=predict(a[start:end+h],c[start:end],bank)
                y=c[end:end+h]
                sq={}
                for k,v in p.items():
                    checks=max(checks,float(abs(v[:h]-short[k][:h]).max()))
                    sq[k]=float(np.sum((y-v[:h])**2))
                out.append(dict(trial=tid,start=start,h=h,local_weight=g,**sq))
    assert checks<1.e-9
    with (ROOT/'segments.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
    stats={}
    for h in (32,128,256):
        bytrial={}
        for tid in data:
            subset=[r for r in out if r['trial']==tid and r['h']==h]
            energy=sum(r['zero'] for r in subset)
            bytrial[tid]={k:sum(r[k] for r in subset)/energy for k in p}
            bytrial[tid]['local_weight']=float(np.mean([r['local_weight'] for r in subset]))
        avg={k:float(np.mean([r[k] for r in bytrial.values()])) for k in bytrial[1]}
        stats[h]=dict(bytrial=bytrial,mean=avg)
        print(h,avg)
    print('256',stats[256],checks)
    (ROOT/'metrics.json').write_text(json.dumps(dict(max_prefix_change=checks,results=stats),indent=2))
if __name__=='__main__':
    with threadpool_limits(1):run()
