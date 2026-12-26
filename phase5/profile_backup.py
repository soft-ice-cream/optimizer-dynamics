"""Replay a full profile matrix in one GPU process, using the original conditional.run."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from . import conditional as core


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('phase5/dense_cuda'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    device='cpu' if args.smoke else 'cuda'
    torch=core.torch
    torch.set_num_threads(2 if args.smoke else min(4, os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    core.model.DEVICE='cpu'
    batch=None
    if not args.smoke:
        args.out.mkdir(exist_ok=True,parents=True)
        batch,_,_=core.model.data()
    start=perf_counter()
    with core.sdpa_kernel(core.SDPBackend.MATH):
        for seed in core.SEEDS:
            for arm in 'WR':
                f=args.out/f'conditional-{arm}-{seed}.json'
                if f.exists() and not args.smoke:
                    d=json.loads(f.read_bytes())
                    assert [d[k] for k in ['arm','seed','backend','smoke']]==[arm,seed,device,False]
                    continue
                job=core.run(seed,arm,device,batch,args.smoke)
                raw=json.dumps(job,allow_nan=False,separators=(',',':'))+'\n'
                if not args.smoke:
                    with f.open('x',encoding='utf8',newline='\n') as stream:
                        stream.write(raw)
                print(arm,seed,'verified',round(perf_counter()-start,1),flush=True)
                if args.smoke:
                    return


if __name__=='__main__':
    main()
