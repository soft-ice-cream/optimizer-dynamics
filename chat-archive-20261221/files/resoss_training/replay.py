"""Actual nonlinear training futures. PyTorch/CUDA, no stochastic model used."""
from pathlib import Path
import time,sys
import numpy as np
import torch
torch.set_num_threads(1)
if hasattr(torch.backends.cuda.matmul,'fp32_precision'):
    torch.backends.cuda.matmul.fp32_precision='ieee'
else:torch.set_float32_matmul_precision('highest')
P=Path(__file__).resolve().parent/'out'
device='cuda' if torch.cuda.is_available() else 'cpu'
N,H,B,W=128,(192 if 'long' in sys.argv else 32),32,24
def ten(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
def parts(t):return t[:,:65*W].view(-1,65,W),t[:,65*W:].view(-1,W+1,10)
def fwd(t,x):
    A,C=parts(t)
    h=torch.tanh(x@A)
    z=h@C[:,:-1]+C[:,None,-1,:]
    return h,z
def loss(t,x,y):
    o=fwd(t,x)[1]
    return -(torch.log_softmax(o,-1)*y).sum(-1).mean(-1)
def grad(t,x,y):
    h,o=fwd(t,x)
    d=(o.softmax(-1)-y)/x.shape[1]
    g=(d@parts(t)[1][:,:-1].transpose(1,2))*(1-h*h)
    ga=x.transpose(1,2)@g
    gc=h.transpose(1,2)@d
    return torch.cat((ga.flatten(1),gc.flatten(1),d.sum(1)),1)
def verify(t,x,y):
    t=t[:4].clone().requires_grad_(True)
    a=grad(t,x[:4],y[:4])
    b=torch.autograd.grad(loss(t,x[:4],y[:4]).sum(),t)[0]
    print('gradient difference from autograd',float((a-b).detach().abs().max()))
    assert (a-b).detach().abs().max()<1e-6
def run():
    print(torch.__version__,device,torch.cuda.get_device_name() if device=='cuda' else '')
    with np.load(P/'data.npz')as b:x,y=ten(b['x']),ten(b['y'])
    tic=time.perf_counter()
    for f,s in enumerate(sorted(P.glob('state_*.npz'))):
        with np.load(s) as z:
            t0=ten(z['t'])[None,:]
            u=ten(z['u'])
            v=ten(z['v'])[None,:].repeat(N,1)
            t=t0.repeat(N,1)
            eta,beta=float(z['eta']),float(z['beta'])
            idx=np.random.default_rng(int(z['seed'])).integers(len(x),size=(H,N,B))
            ind=torch.as_tensor(idx,device=device)
            if not f:verify(t,x[ind[0]],y[ind[0]])
            monitor_x=x[:128][None].expand(N,-1,-1)
            monitor_y=y[:128][None].expand(N,-1,-1)
            probs=[loss(t,monitor_x,monitor_y)]
            shift=[(t-t0)@u]
            for h in range(H):
                g=grad(t,x[ind[h]],y[ind[h]])
                if h==0:
                    err=abs((g@u).cpu().numpy()-z['gi'][idx[0]].mean(1)).max()
                    assert err<3e-5,err
                v=beta*v-eta*g
                t=t+v
                probs.append(loss(t,monitor_x,monitor_y))
                shift.append((t-t0)@u)
            a=torch.stack(probs).cpu().numpy()
            b=torch.stack(shift).cpu().numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all()
            if H==192:
                with np.load(P/s.name.replace('state_','paths_'))as ref:
                    assert np.allclose(a[:33],ref['loss'],atol=1e-5) and np.allclose(b[:33],ref['shift'],atol=1e-5)
            np.savez(P/s.name.replace('state_','paths_' if H==32 else 'extended_'),loss=a,shift=b)
        if (f+1)%18==0:print(f+1,round(time.perf_counter()-tic,3))
    assert f+1==108
if __name__=='__main__':run()
