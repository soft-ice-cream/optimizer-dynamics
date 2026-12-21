"""Reanalyse 12 paired trajectories without torch. See PROTOCOL.md for decisions."""
import base64
import json
import sys
import zlib
from pathlib import Path
import numpy as np

def episodes(x):
    ids, hits = [], []
    for t in range(32,len(x)-8):
        prev = x[t-32:t]
        m = np.median(prev)
        mad = np.median(abs(prev-m))
        if x[t]-m > max(.1,6*1.4826*mad):
            ids.append(t)
            if x[t+1:t+9].mean()-m > .05:
                hits.append(t)
    first = [i for j,i in enumerate(hits) if not j or i-hits[j-1]>32]
    return ids, first

def tone(x,k=None):
    # Exploratory, frequency selection on seed 2101 only, fixed for the two others.
    n = 192
    t = np.arange(n)-95.5
    z = np.array(x[-3*n:],float).reshape(3,n)
    z = z-z.mean(1,keepdims=True)-np.outer(z@t/(t@t),t)
    f = np.fft.rfft(z*np.hanning(n))
    s = abs(f)**2
    def fraction(j):
        return s[:,j-1:j+2].sum(1)/np.maximum(s[:,1:].sum(1),1e-30)
    if k is None:
        k = max(range(8,49),key=lambda i:np.median(fraction(i)))
    c = f[:,k]
    r = np.exp(2j*np.pi*k*np.arange(n)/n)
    obs = abs(c.sum())
    shifts = abs(c[0]+c[1]*r[:,None]+c[2]*r[None,:])
    # Conditional phase reference, never a calibrated test of the optimization law.
    return k, fraction(k), obs/max(abs(c).sum(),1e-30), (shifts>=obs-1e-10*max(1,obs)).mean()

def load(path,expected=12):
    data = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        d = json.loads(line)
        k = d['seed'],d['beta'],d['warm']
        assert k not in data
        a = np.frombuffer(zlib.decompress(base64.b64decode(d['trace'])),dtype='<f4').astype(float)
        a = a.reshape(d['steps'],7)
        vals = np.asarray(d['val'])
        if len(a)!=675 or len(vals)!=3 or not (np.isfinite(a).all() and np.isfinite(vals).all()):
            raise ValueError(f'Incomplete or nonfinite arm {k}')
        data[k] = a,vals
    assert len(data)==expected
    return data

def run(data):
    seeds = (2101,2102,2103)
    rows = {}
    for beta in (.90,.95):
        for warm in (0,1):
            k = None
            vals = []
            for seed in seeds:
                a,v = data[seed,beta,warm]
                vals.append(v)
                ids,events = episodes(a[:,0])
                k,f,phase,ref = tone(a[:,2],k)
                print(seed,beta,warm,"rises",ids,"sustained",events,"startup max",round(a[:32,0].max(),3),
                      "patch k",k,"shares",np.round(f,3),"phase",round(phase,3),"reference",round(ref,4))
            rows[beta,warm] = np.array(vals)
            print("mean CE and accuracy per epoch",np.mean(vals,0))
    for beta in (.9,.95):
        delta = rows[beta,1]-rows[beta,0]
        print("warm minus cold",beta,delta[:,-1],"mean",delta.mean(0)[-1])
    for warm in (0,1):
        delta = rows[.95,warm]-rows[.9,warm]
        print("beta=.95 minus .9",warm,delta[:,-1],"mean",delta.mean(0)[-1])
    ix = rows[.95,1]-rows[.95,0]-rows[.9,1]+rows[.9,0]
    print("interaction",ix[:,-1],"mean",ix.mean(0)[-1])
    for seed in seeds:
        for warm in (0,1):
            x,y = (data[seed,b,warm][0] for b in (.9,.95))
            np.testing.assert_allclose(x[0],y[0],rtol=2e-5,atol=1e-5)
        np.testing.assert_allclose(data[seed,.90,0][0][0],data[seed,.90,1][0][0],rtol=2e-5,atol=1e-5)

if __name__=='__main__':
    run(load(sys.argv[1] if len(sys.argv)>1 else 'screen.jsonl'))
