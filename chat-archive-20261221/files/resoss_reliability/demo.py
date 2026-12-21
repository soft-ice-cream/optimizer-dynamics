"""One-way reconstruction of a rotation channel from its prefix and a continuing displacement."""
from physics import *
from scipy.special import expit
from transfer_data import features
from mismatch import branches,mix,params
from itertools import product
from functools import lru_cache
import json,time

@lru_cache(maxsize=3)
def weights(net):
    with np.load(OUT/f'{net}_273.npz') as f:return dict(f)

def run_gru(x,net):
    p=weights(net)
    u=(x*p['mask'])@p['rnn.weight_ih_l0'].T+p['rnn.bias_ih_l0']
    mem=np.zeros((len(x),48),dtype=np.float32)
    out=[]
    for t in range(x.shape[1]):
        ir,iz,ih=np.split(u[:,t],3,1)
        hr,hz,hh=np.split(mem@p['rnn.weight_hh_l0'].T+p['rnn.bias_hh_l0'],3,1)
        h=np.tanh(ih+expit(ir+hr)*hh)
        mem=h+expit(iz+hz)*(mem-h)
        if t>=N:out.append(mem)
    z=np.stack(out,1)@p['head.0.weight'].T+p['head.0.bias']
    return ((z*expit(z))@p['head.2.weight'].T+p['head.2.bias'])[:,:,0]

def reconstruct(aux,target_history,position,method='evidence'):
    """Inputs are (batch,96+g), (batch,96), scalar. Return (batch,g), 1<=g<=96.
    The padding after g for short windows is never used in a returned estimate.
    Trained for this particular dimensionless system, not a generic audio tool.
    """
    aux=np.asarray(aux,float);r=np.asarray(target_history,float)
    if (aux.ndim!=2 or r.shape!=(len(aux),N) or not N<aux.shape[1]<=T or
        not 0<=position<=1 or not np.isfinite(aux).all() or not np.isfinite(r).all()):
        raise ValueError('expected finite 96+g and 96 sample inputs and position in [0,1]')
    g=aux.shape[1]-N
    a=np.pad(aux.T,((0,H-g),(0,0)))
    pos=float(position)
    obs=(a,r.T,None)
    if method=='raw':
        x=np.zeros((len(aux),T,11),'f')
        x[:,:,0]=a.T
        x[:,:N,1]=r
        x[:,:N,2]=1
        x[:,:,3]=pos
        return run_gru(x,method)[:,:g]
    if method in ('evidence','candidate'):
        x,_=features(a,r.T,pos)
        return run_gru(x,method)[:,:g]
    if method=='mix50':
        return mix(*branches(obs,pos,'nominal')[1:]).T[:,:g]
    if method=='grid':
        total=np.zeros_like(a[N:]);norm=total.copy();peak=norm-np.inf
        for f1,f2 in product([.92,1.,1.08],repeat=2):
            lh,u,l,v,k=branches(obs,pos,params(f1,f2,.9,1))
            for z,logp in ((u,l),(v,k)):
                s=logp+lh
                new=np.maximum(peak,s)
                f=np.exp(peak-new)
                w=np.exp(s-new)
                total=total*f+z*w
                norm=norm*f+w
                peak=new
        return (total/norm).T[:,:g]
    raise ValueError('unknown method')

def benchmark():
    dr=drivers(7108320+3000,512,'nominal')
    a,r,y=observations(dr,.25)
    a,r,y=[x.T[:64].copy() for x in (a,r,y)]
    times={};errors={};cpu_delta={}
    for key in ['raw','candidate','evidence','mix50','grid']:
        def call():return reconstruct(a,r,.25,key)
        out=call()
        pre=reconstruct(a[:,:N+16],r,.25,key)
        np.testing.assert_allclose(pre,out[:,:16],atol=2.e-6,rtol=0)
        if key in ('evidence','raw','candidate'):
            ref=np.load(OUT/f'loss_{key}_273.npz')['same'].reshape(6,1024)[3,:64]
            cpu_delta[key]=float(np.max(abs(out-np.load(OUT/f'{key}_reference.npy'))))
            assert cpu_delta[key]<1.e-5
        else:
            ref=np.load(OUT/'transfer_losses.npz')[f'same_{key}'][0,3,0,:64]
        diff=np.max(abs(((out-y)**2).mean(1)-ref))
        errors[key]=float(diff)
        # CUDA training-evaluation kernels differ slightly from CPU PyTorch.
        assert diff<(1.e-3 if key in cpu_delta else 1.e-5)
        ts=[]
        for i in range(9):
            t=time.perf_counter()
            call()
            ts.append((time.perf_counter()-t)*1000)
        times[key]=float(np.median(ts))
    record=dict(batch=64,history=N,gap=H,median_ms=times,max_record_loss_error=errors,
                max_abs_vs_cpu_torch=cpu_delta,prefix_invariance=True)
    print(record)
    (OUT/'runtime.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__': benchmark()
