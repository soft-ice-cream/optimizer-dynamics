"""Causal EKF, 7-point UKF, and Gaussian moment filters with a shared prior."""
import numpy as np
import numba as nb
from math import sin,cos,sqrt,exp,log
from data import TAU,N,REGIMES,SIZES,load,OUT,WORK
from time import monotonic
import json
nb.set_num_threads(min(8,nb.config.NUMBA_NUM_THREADS))
INIT=128
SD=(0.,.00005,.00015,.0004)
RHO=(0.,.6,1.)
GRID=[(s,r) for s in SD for r in RHO]
TEMPS=(1.,2.,4.,8.,16.,32.)
METHODS=['EKF','UKF','GM']

def initialize(x):
    idx=np.arange(120,500)
    res=[]
    for start in range(0,len(x),512):
        z=np.fft.rfft(x[start:start+512,:INIT],n=4096)
        power=np.abs(z)**2
        k=idx[np.argmax(power[:,idx]+power[:,2*idx],axis=1)]
        row=np.arange(len(k))
        w=k*TAU/4096
        a=np.angle(z[row,k])+w*(INIT-1)
        b=np.angle(z[row,2*k])+w*(2*INIT-2)
        res.append(np.stack([a,b,w],1))
    return np.ascontiguousarray(np.vstack(res))

@nb.njit(cache=True,parallel=True)
def filter_all(x,h,start,band,kind,sig,rho,snap=None):
    size=len(x)
    out=np.empty((size,5))
    q=(TAU*sig)**2
    for i in nb.prange(size):
        a,b,w=start[i,0],start[i,1],start[i,2]
        A,B,C,D,E,F=.10,.18,.0001,0.,0.,0.
        ll,w0=0.,0.
        for j in range(INIT,N+h[i]):
            a+=w
            b+=2*w
            A+=2*E+C+.0016+q/3
            B+=4*F+4*C+.0064+4*q/3
            D+=2*E+F+2*C+.0032*rho+2*q/3
            E+=C+.5*q
            F+=2*C+q
            C+=q
            u=1.0 if j<N or band==2 else 0.0
            v=1.0 if j<N or band==1 else 0.0
            ca=u*cos(a)
            cb=v*cos(b)
            sa=u*sin(a)
            sb=v*sin(b)
            if kind==1:
                # Cholesky columns times sqrt(3+lambda), lambda=1, beta=0.
                l=sqrt(max(1.e-15,A))
                m=D/l
                n=E/l
                o=sqrt(max(1.e-15,B-m*m))
                p=(F-m*n)/o
                z0=ca+cb
                e1=ca*cos(2*l)+cb*cos(2*m)
                d1=-sa*sin(2*l)-sb*sin(2*m)
                e2=ca+cb*cos(2*o)
                d2=-sb*sin(2*o)
                z=.5*z0+.25*(e1+e2)
                S=1+.5*(z0-z)**2+.25*((e1-z)**2+(e2-z)**2+d1*d1+d2*d2)
                c1=.5*d1*l
                c2=.5*(d1*m+d2*o)
                c3=.5*(d1*n+d2*p)
            else:
                fa,fb=1.,1.
                if kind==2:
                    fa,fb=exp(-A/2),exp(-B/2)
                ha,hb=-sa*fa,-sb*fb
                z=ca*fa+cb*fb
                c1=A*ha+D*hb
                c2=D*ha+B*hb
                c3=E*ha+F*hb
                S=1+ha*c1+hb*c2
                if kind==2:
                    S=1+.5*(u+v+(ca*ca-sa*sa)*fa**4+(cb*cb-sb*sb)*fb**4)-z*z
                    if u*v:
                        S+=(ca*cb-sa*sb)*exp(-.5*(A+B+2*D))+(ca*cb+sa*sb)*exp(-.5*(A+B-2*D))
            inv=1./S
            e=x[i,j]-z
            ll-=.5*(log(S)+e*e*inv)
            if snap is not None:
                if j==N-97: snap[i,0]=ll
                if j==N-1: snap[i,1]=ll
            a+=c1*inv*e
            b+=c2*inv*e
            w+=c3*inv*e
            A-=c1*c1*inv
            B-=c2*c2*inv
            C-=c3*c3*inv
            D-=c1*c2*inv
            E-=c1*c3*inv
            F-=c2*c3*inv
            if j==N-1:
                w0=w/TAU
        out[i,0]=a if band==1 else b
        out[i,1]=A if band==1 else B
        out[i,2]=w0
        out[i,3]=ll
        out[i,4]=4*A+B-4*D
    return out

def candidates(data,band,kind,prior):
    raw=np.stack([filter_all(data['x'],data['h'],prior,band,kind,s,r) for s,r in GRID])
    assert np.isfinite(raw).all() and raw[:,:,[1,4]].min()>-1.e-8
    angle,var,f,ll,psi=raw.transpose(2,0,1)
    return np.exp(1j*angle-.5*var),f,ll,psi

def weights(ll,temp):
    a=np.exp((ll-ll.max(0))/temp)
    return a/a.sum(0)

def calibrate(y,h,unit):
    target=(y*unit.conj()).real
    rates=np.arange(0,301)/10000
    Z=np.exp(-np.outer(rates,h))
    gain=np.clip((Z*target).sum(1)/(Z**2).sum(1),0,1)
    err=((Z*gain[:,None]-target)**2).mean(1)
    j=err.argmin()
    return dict(rate=float(rates[j]),gain=float(gain[j]),
        bygap=[float(np.clip(target[h==k].mean(),0,1)) for k in (16,64,128)])

def unit(z): return z/np.maximum(np.abs(z),1.e-15)

def main(band):
    opts={}
    for split in SIZES:
        data=load(band,split)
        h,y=data['h'],data['y']
        prior=initialize(data['x'])
        rec={}
        for kind,name in enumerate(METHODS):
            t=monotonic()
            pred,f,ll,psi=candidates(data,band,kind,prior)
            if split=='val':
                loss=(np.abs(pred-y)**2).mean(1)
                idx=int(loss.argmin())
                bl=[float((np.abs((weights(ll,temp)*pred).sum(0)-y)**2).mean()) for temp in TEMPS]
                opts[name]=dict(idx=idx,sig=GRID[idx][0],rho=GRID[idx][1],loss=loss.tolist(),
                                temps=list(TEMPS),bank_loss=bl,temp=TEMPS[np.argmin(bl)])
            cfg=opts[name]
            j=cfg['idx']
            W=weights(ll,cfg['temp'])
            bank=(pred*W).sum(0)
            rec[name]=pred[j]
            rec[name+'_f']=f[j]
            rec[name+'_bank']=bank
            # Frequency diagnostic must use prefix information only; past
            # evidence is reconstructed in a separate prefix-only pass below.
            if name=='GM':
                if split=='val':
                    opts['memory']=calibrate(y,h,unit(bank))
                g=opts['memory']
                rec['unit']=unit(bank)
                rec['exp']=unit(bank)*g['gain']*np.exp(-g['rate']*h)
                rec['bygap']=unit(bank)*np.array(g['bygap'])[np.searchsorted([16,64,128],h)]
                rec['GM_bank_untempered']=(pred*weights(ll,1)).sum(0)
                rec['GM_fixedbank']=(pred[:3]*weights(ll[:3],cfg['temp'])).sum(0)
                rec['GM_posterior']=W.T
                rec['GM_psiVar']=(W*psi).sum(0)
            print(band,split,name,round(monotonic()-t,2),GRID[j],cfg['temp'],*[round(np.mean(abs(z-y)**2),6) for z in (pred[j],bank)],flush=True)
            if split=='test':
                pre={**data,'h':h*0}
                _,_,pll,_=candidates(pre,band,kind,prior)
                rec[name+'_bank_f']=(f*weights(pll,cfg['temp'])).sum(0)
        if split=='val':
            (OUT/f'choice_{band}.json').write_text(json.dumps(opts,indent=2))
        np.savez(WORK/f'track_{band}_{split}.npz',**rec)

if __name__=='__main__':
    for d in (1,2): main(d)
