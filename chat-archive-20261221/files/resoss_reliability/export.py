"""Export all trainable parameters needed for the small offline demo."""
import torch
import numpy as np
from learn import Net
from pathlib import Path
root=Path(__file__).resolve().parent/'results'
for k in ('evidence','raw','candidate'):
    ck=torch.load(root/f'dr_{k}_273.pt',weights_only=True,map_location='cpu')
    np.savez(root/f'{k}_273.npz',**{n:t.numpy() for n,t in ck.items()})
    net=Net(11)
    net.load_state_dict(ck)
    with np.load(root.parent/'work'/'dr_same.npz') as f:
        x=torch.tensor(f['x'].reshape(6,1024,192,11)[3,:64])
    with torch.no_grad():
        np.save(root/f'{k}_reference.npy',net(x).numpy())
