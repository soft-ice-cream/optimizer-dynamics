"""Step-32 state replacement attribution. Uses only the locked runner."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import torch
from . import runner as r

SEEDS=(7501,7502,7503,7504); LRS=(.001,.003); T0=32
OUT=r.HERE/'records'/'state_replace'; OUT.mkdir(parents=True,exist_ok=True)

def snap(seed,lr,method):
    p=r.CHECKPOINTS/(r.tag(seed,lr,method)+'.pt')
    if not p.exists(): raise FileNotFoundError(p)
    return torch.load(p,map_location='cpu',weights_only=True)

def suffix(batch,rng,perm):
    # finish the first epoch after step 32, then generate epochs 2..30
    yield from ((ids,cache) for ids in perm[T0*r.B:(T0+1)*r.B].split(r.B)
                for cache in [list(zip(*[batch(ids,rng)]))])

def batches_after32(batch,rng,perm):
    for ids in perm[T0*r.B:].split(r.B):
        x,y=batch(ids,rng); yield ids,list(zip(x.split(r.MICRO),y.split(r.MICRO)))
    for _ in range(29):
        for ids in r.epoch_indices(rng):
            x,y=batch(ids,rng); yield ids,list(zip(x.split(r.MICRO),y.split(r.MICRO)))

def run(seed,lr,variant):
    name=f'{seed}_{lr:g}_{variant}'; path=OUT/(name+'.json')
    if path.exists(): return json.loads(path.read_bytes())
    cold=snap(seed,lr,r.COLD); warm=snap(seed,lr,r.WARM)
    source={'W':warm,'P':cold}
    theta,m,v=(source[variant[0]]['state']['theta'],source[variant[1]]['state']['m'],source[variant[2]]['state']['v'])
    state=dict(theta=theta,m=m,v=v,control=warm['state']['control'],rng=warm['state']['rng'],layout=warm['state']['layout'])
    # Each variant starts from the corresponding state but consumes the same
    # post-32 random stream. The warm snapshot contains the common RNG state.
    engine=r.Engine(); batch,vx,vy=r.train.data(); rng=torch.Generator(device='cuda')
    engine.restore(state,rng); perm=warm['permutation'].to('cuda')
    vals=[]; t0=time.monotonic()
    for t,(ids,cache) in enumerate(batches_after32(batch,rng,perm),T0+1):
        engine.step(cache,t,lr,r.WARM,diagnose=False)
        if t in r.CHECKS:
            vals.append(dict(step=t,**engine.evaluate(vx,vy)))
    rec=dict(seed=seed,eta_max=lr,variant=variant,steps=6750,val=vals,runtime_s=time.monotonic()-t0,
             source={'theta':variant[0],'m':variant[1],'v':variant[2]},
             suffix_rng_sha256=__import__('hashlib').sha256(rng.get_state().cpu().numpy().tobytes()).hexdigest())
    path.write_text(json.dumps(rec,indent=2),encoding='utf8'); return rec

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--all',action='store_true',required=True); ap.parse_args()
    r.configure(); r.check()
    for seed in SEEDS:
        for lr in LRS:
            for variant in ('WWP','PPW','PWW'):
                rec=run(seed,lr,variant); print('STATE_REPLACE',rec['seed'],rec['eta_max'],rec['variant'],rec['val'][-1],flush=True)
    print('state replacement complete',flush=True)

if __name__=='__main__': main()
