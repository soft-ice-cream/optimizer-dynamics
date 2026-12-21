"""Causal actions. This module never sees the missing response or true scenario."""
from plant import *
from functools import lru_cache
from math import log,exp,sqrt
ALPHA=.05
KEYS=['open','independent','mix2','grid18','bank','point0','ledger0','point02',
      'ledger02','all0','hull','half','gru','enhanced','oracle']
BETA=np.array([0.,0.,0.,0.,0.,0.,0.,.02,.02,0.,0.,0.,0.,0.,0.])

@nb.njit(cache=True,parallel=True)
def actions(m,ll,alpha):
    # Layout: independent simulations, time, hypothesis
    G=m.shape[2]-2
    B=m.shape[0]
    out=np.empty((B,12,H))
    monitor=np.empty((B,4,H))
    for i in nb.prange(B):
        spend=np.zeros((3,G))
        live=np.ones(G,np.bool_)
        for u in range(H+1):
            peak=np.max(ll[i,u,:G])
            norm=0.
            value=0.
            for j in range(G):
                weight=exp(ll[i,u,j]-peak)
                norm+=weight
                if u>0:value+=weight*m[i,u-1,j]
            logavg=peak+log(norm/G)
            lim=logavg+log(alpha)
            for j in range(G):
                if ll[i,u,j]<=lim:live[j]=False
            if u==0:continue
            t=u-1
            b=m[i,t,G+1]
            target=value/norm
            dist=abs(target-b)
            sign=1. if target>b else -1.
            a1=dist;a2=dist;a3=dist;a4=dist;a5=dist;a6=dist
            count=0
            for j in range(G):
                z=sign*(m[i,t,j]-b)
                # all0 keeps even hypotheses rejected by the likelihood test
                a5=min(a5,z+sqrt(max(0.,z*z-spend[2,j])))
                if live[j]:
                    count+=1
                    a1=min(a1,max(0.,2*z))
                    a2=min(a2,z+sqrt(max(0.,z*z-spend[0,j])))
                    a3=min(a3,z+sqrt(z*z+.02))
                    a4=min(a4,z+sqrt(max(0.,z*z+.02*u-spend[1,j])))
                    a6=min(a6,max(0.,z))
            if count==0:
                a1=a2=a3=a4=a6=0.
            a2=max(0.,a2);a4=max(0.,a4);a5=max(0.,a5)
            for j in range(G):
                z=sign*(m[i,t,j]-b)
                spend[2,j]+=a5*(a5-2*z)
                if live[j]:
                    spend[0,j]+=a2*(a2-2*z)
                    spend[1,j]+=a4*(a4-2*z)
            p=max(ll[i,u,NEG],ll[i,u,PLUS])
            r=exp(ll[i,u,NEG]-p)
            s=exp(ll[i,u,PLUS]-p)
            ref=(m[i,t,NEG]*r+m[i,t,PLUS]*s)/(r+s)
            p=-1.e100
            for j in OLD:p=max(p,ll[i,u,j])
            small=0.;mass=0.
            for j in OLD:
                w=exp(ll[i,u,j]-p)
                small+=w*m[i,t,j]
                mass+=w
            out[i,0,t]=b
            out[i,1,t]=m[i,t,G]
            out[i,2,t]=ref
            out[i,3,t]=small/mass
            out[i,4,t]=target
            out[i,5,t]=b+sign*a1
            out[i,6,t]=b+sign*a2
            out[i,7,t]=b+sign*a3
            out[i,8,t]=b+sign*a4
            out[i,9,t]=b+sign*a5
            out[i,10,t]=b+sign*a6
            out[i,11,t]=.5*(b+target)
            monitor[i,0,t]=count
            monitor[i,1,t]=lim
            monitor[i,2,t]=a2
            monitor[i,3,t]=dist
    return out,monitor

@lru_cache(None)
def load_nn(net):
    with np.load(OUT/f'{net}_273.npz') as f:return dict(f)

def run_nn(aux,pre,pos,m,ll,net):
    # Frozen 273 checkpoints from resoss_reliability. No tuning on this experiment.
    p=load_nn(net)
    x=np.zeros((len(aux),N+H,11),'f')
    x[:,:,0]=aux
    x[:,:N,1]=pre
    x[:,:N,2]=1
    x[:,:,3]=pos
    if net=='evidence':
        x[:,N:,4:8]=m[:,[G+1,G,PLUS,NEG]].transpose(0,2,1)
        x[:,N:,8:10]=np.diff(ll[:,[PLUS,NEG]],axis=2).transpose(0,2,1)
        x[:,N:,10]=2*expit(ll[:,PLUS,1:]-ll[:,NEG,1:])-1
    v=(x*p['mask'])@p['rnn.weight_ih_l0'].T+p['rnn.bias_ih_l0']
    mem=np.zeros((len(x),48),dtype=np.float32)
    buf=[]
    for t in range(x.shape[1]):
        ir,iz,ih=np.split(v[:,t],3,1)
        hr,hz,hh=np.split(mem@p['rnn.weight_hh_l0'].T+p['rnn.bias_hh_l0'],3,1)
        h=np.tanh(ih+expit(ir+hr)*hh)
        mem=h+expit(iz+hz)*(mem-h)
        if t>=N:buf.append(mem)
    z=np.stack(buf,1)@p['head.0.weight'].T+p['head.0.bias']
    return ((z*expit(z))@p['head.2.weight'].T+p['head.2.bias'])[:,:,0]

def estimate(a,history,pos,plan=None,with_gru=False):
    if plan is None:plan=bank(pos)
    m,ll=track(a,history,pos,pos,*plan)
    z,diag=actions(np.ascontiguousarray(m.transpose(0,2,1)),np.ascontiguousarray(ll.transpose(0,2,1)),ALPHA)
    if with_gru:
        nn=[run_nn(a,history,pos,m,ll,name)[:,None] for name in ('raw','evidence')]
        z=np.concatenate([z,*nn],axis=1)
    return z,diag,ll

def reconstruct(a,history,pos,method='ledger0'):
    """Prefix and ongoing auxiliary measurement shaped [B,N+t], target history [B,N]."""
    a=np.asarray(a,dtype=float)
    history=np.asarray(history,dtype=float)
    if a.ndim!=2 or history.shape!=(len(a),N) or not N<a.shape[1]<=N+H or not 0<=pos<=1:
        raise ValueError('expected [B,96+t] and [B,96], 1<=t<=96, position in [0,1]')
    if method not in KEYS[:-1] or not np.isfinite(a).all() or not np.isfinite(history).all():
        raise ValueError('invalid method or missing values')
    t=a.shape[1]-N
    a=np.pad(a,((0,0),(0,H-t)))
    z,_,_=estimate(a,np.ascontiguousarray(history),pos,with_gru=method in ('gru','enhanced'))
    return z[:,KEYS.index(method),:t]
