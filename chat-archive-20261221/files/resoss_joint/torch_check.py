"""Validate exported weights using CPU PyTorch without loading the simulator."""
from train import Corrector,torch
from data import *
torch.set_num_threads(1)
with torch.inference_mode():
    net=Corrector().eval()
    for model,k in [('joint273','trigger_samples'),('wide273','wide_example0'),('wide273','wide_example1')]:
        with np.load(OUT/f'{k}.npz') as f:z=dict(f)
        with np.load(WEIGHTS/f'{model}.npz') as f:
            net.load_state_dict({key:torch.from_numpy(f[key]) for key in f.files})
        x=features(z['a'],z['pre'],z['pos'],z['b'])
        y=net(torch.from_numpy(x)).numpy().astype(float)
        thr=.55 if model=='joint273' else json.loads((OUT/'broad.json').read_text())['level']
        y[np.maximum.accumulate(abs(y),axis=1)<=thr]=0.
        left=np.full(len(y),24.)
        power=np.full(len(y),38.4)
        for j in range(H):
            b=z['b'][:,j]
            m=np.sqrt(b*b+np.maximum(power,0.))
            u=np.clip(y[:,j]+b,-m,m)-b
            ell=np.sqrt(np.maximum(left,0.))
            y[:,j]=np.clip(u,-ell,ell)
            power-=np.maximum(y[:,j]*(y[:,j]+2*b),0.)
            left-=y[:,j]**2
        err=np.max(np.abs(y-z['d' if model=='joint273' else 'u']))
        print(model,k,'maximum difference in corrections',err)
        assert err<1.e-4
