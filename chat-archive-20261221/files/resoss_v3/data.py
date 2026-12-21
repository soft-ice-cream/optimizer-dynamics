"""Fresh balanced records. Predetermined random streams, no external data."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
OUT=ROOT/'results'
N=512
L=N+128
REGIMES=['fixed','chirp','sinFM','diffusion','jump','crossing','switch']
SIZES={'val':192,'test':1152}
TAU=2*np.pi
SIG=.00015
def generate(mode,band,split,offset=0,stress=False):
    m=SIZES[split]
    seed=891000+1000*(split=='test')+100*band+REGIMES.index(mode)+offset
    r=np.random.default_rng(seed)
    rows=np.arange(m)
    h=np.array([16,64,128])[rows%3]
    shared=rows%6<3
    t=np.arange(L)+1-N
    f=r.uniform(.04,.10,(m,1))
    sigma=.000225 if stress else SIG
    d=r.choice([-1,1],(m,1))
    C=f*t
    if mode=='chirp':
        C=C+.005*d*t**2/(2*N)
    elif mode=='sinFM':
        om=TAU/r.uniform(180,380,(m,1))
        z=r.uniform(0,TAU,(m,1))
        C=C+.003*(np.cos(z)-np.cos(z+om*t))/om
        f=f+.003*np.sin(z)
    elif mode in ['diffusion','switch']:
        dw=sigma*r.normal(size=(m,L))
        F=f+dw.cumsum(1)
        C=np.cumsum(F-.5*dw+sigma/np.sqrt(12)*r.normal(size=(m,L)),1)
        C=C-C[:,N-1:N]
        f=F[:,N-1:N]
    elif mode=='jump':
        jump=r.integers(60,161,(m,1))
        C=C+.006*d*(np.maximum(t+jump,0)-jump)
        f=f+.006*d
    C*=TAU
    u,v=(0.05 if stress else 0.04)*r.normal(size=(2,m,L))
    on=shared[:,None]
    if mode=='switch':
        # Initially linked then decoupled, or vice versa. Keep final state.
        on=np.logical_xor(on,t>-r.integers(48,129,(m,1)))
    a=C+np.cumsum(u,1)+r.uniform(0,TAU,(m,1))
    b=2*(C+np.cumsum(np.where(on,u,v),1))+r.uniform(0,TAU,(m,1))
    x=(np.cos(a)*((t<=0)|(band==2))+np.cos(b)*((t<=0)|(band==1))
         +(10**(.15) if stress else 1.)*r.normal(size=(m,L)))
    if mode=='crossing':
        delta=t-r.uniform(-96,16,(m,1))
        x+=.75*np.cos(TAU*(C/TAU+.5*d*.000045*delta**2)+r.uniform(0,TAU,(m,1)))
    end=N+h-1
    x[t>h[:,None]]=0
    y=np.exp(1j*(a if band==1 else b)[rows,end])
    # Only meaningful on the records linked at the gap. Change only the
    # missing branch's future residual innovations; observations unchanged.
    phase=(a if band==1 else b)[:,N-1]
    broken=np.exp(1j*(phase+band*(C[rows,end]+np.cumsum(v[:,N:],1)[rows,h-1])))
    linked=~shared if mode=='switch' else shared
    return dict(x=x.astype('f'),h=h,y=y,broken=broken,initial=shared,linked=linked,
                f=f.ravel(),C=C.astype('f'))

def path(mode,band,split):
    return WORK/f'{mode}_{band}_{split}.npz'

def load(band,split):
    items=[]
    for mode in REGIMES:
        with np.load(path(mode,band,split)) as f:
            items.append(dict(f))
    return {k:np.concatenate([i[k] for i in items]) for k in items[0]}

if __name__=='__main__':
    for p in (WORK,OUT): p.mkdir(exist_ok=True)
    for split in SIZES:
        for band in (1,2):
            for mode in REGIMES:
                np.savez(path(mode,band,split),**generate(mode,band,split))
