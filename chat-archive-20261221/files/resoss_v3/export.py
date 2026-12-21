"""Make the trained combiner CPU-portable and time the v2 CPU readout."""
import torch
from v2 import V2,restore,features,controls,estimate
import numpy as np
from data import OUT,WORK,load,N
from statistics import median
import time,json

@torch.no_grad()
def run():
    for b in (1,2):
        for seed in (161,271,389,491,593):
            ck=torch.load(OUT/f'gate_{b}_Y_{seed}.pt',weights_only=True,map_location='cpu')
            mlp={k.replace('.','_'):v.numpy() for k,v in ck['model'].items()}
            np.savez(OUT/f'cpu_{b}_{seed}.npz',mu=ck['mu'].numpy(),sd=ck['sd'].numpy(),
                     scale=ck['scale'],temp=json.loads((OUT/f'choice_{b}.json').read_text())['EKF']['temp'],
                     **mlp)
    d=load(2,'test')
    ids=np.arange(256)*31
    x,h=(torch.tensor(d[k][ids]) for k in ('x','h'))
    co,net,tab,cal=restore(V2/'models'/'all_2_161.pt','cpu')
    def solve(sweep):
        f,v=estimate(x[:,:N],1.5545861721038818) if sweep else (None,None)
        ft=features(x,h,N,2,known=f,sweep=v,controls=False)
        b,d,g=controls(ft,co,net,tab,['six'])
        return b+cal['six'][.05]['scale']*g['six']*d
    rows={}
    for nt in [2,8]:
        torch.set_num_threads(nt)
        for sweep in (False,True):
            for _ in range(5): solve(sweep)
            times=[]
            for j in range(11):
                t=time.perf_counter()
                for _ in range(5): solve(sweep)
                times.append(200*(time.perf_counter()-t))
            rows[('chirp' if sweep else 'static')+str(nt)]=median(times)
    print(rows)
    (OUT/'v2_cpu_ms.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__': run()
