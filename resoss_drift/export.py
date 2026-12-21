"""Export anonymous path-level diagnostics from original prediction archives."""
from pathlib import Path
import numpy as np
import json

def collect(root):
    folder = Path(root)/'confirm'
    with np.load(folder/'labels.npz') as data:
        y = data['y']
    def loss(a):
        return -a[...,np.arange(len(y)),y].mean(-1)
    a_rows,b_rows,spread = [],[],[]
    for seed in range(1002,1008):
        def load(part):
            arrays = []
            for t in range(4):
                with np.load(folder/str(seed)/f'{part}{t}.npz') as data:
                    arrays.append(data['logp'])
            return np.stack(arrays)
        a_rows.append(loss(load('A')).reshape(4,6))
        z = load('B')
        zc = z-z.mean(-1,keepdims=True)
        spread.append(zc.mean(0).var(0).mean((-1,-2)))
        b_rows.append(np.stack([loss(z),np.linalg.norm(zc,axis=-1).mean(-1),
                                np.exp(z.max(-1)).mean(-1),(z.argmax(-1)==y).mean(-1),
                                -(np.exp(z)*z).sum(-1).mean(-1)],axis=-1))
    pilot = []
    for j in range(16):
        with np.load(Path(root)/'pool_val_1001'/f'pair_{j:02}.npz') as data:
            assert np.array_equal(data['labels'],y)
            pilot.append(loss(data['logp']).reshape(2,15))
    return {k:np.array(v).tolist() for k,v in dict(A=a_rows,B=b_rows,spread=spread,pilot=pilot).items()}

if __name__=='__main__':
    print(json.dumps(collect(Path(__file__).resolve().parent/'out'),separators=(',',':')))
