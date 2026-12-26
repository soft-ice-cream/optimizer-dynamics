"""Compare random starts without publishing parameters. No data or training needed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import train

ROOT=Path(__file__).resolve().parent
SEEDS=range(6701,6709)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def bins(x, power, offsets):
    # Per 32 coordinates, select an origin in [0,1) far from rounding boundaries.
    # Only the origin indices and one hash are stored. Both machines use the SAME origins.
    y=x.astype(np.float64).reshape(-1,32)*(2.**power)
    if offsets is None:
        z=y[:,:,None]+np.arange(32)/32.
        gaps=np.abs((z-np.floor(z))-.5)
        offsets=gaps.min(1).argmax(1).tolist()
    quant=np.floor(y+np.array(offsets)[:,None]/32.+.5).astype('<i4')
    return offsets,digest(quant)


def fingerprint(seed, reference=None):
    torch.manual_seed(seed)
    params={k:p.detach().reshape(-1).numpy() for k,p in train.ViT().named_parameters()}
    token=np.concatenate([params[k] for k in ('cls','pos')])
    other=np.concatenate([p for k,p in params.items() if k not in ('cls','pos')])
    entry=dict(init=digest(np.concatenate(list(params.values()))), tokens=digest(token),
               cls=digest(params['cls']), pos=digest(params['pos']), rest=digest(other),
               n_token=token.size, n_rest=other.size, bins={})
    if reference is None:
        entry['offsets']={}
    for power in (16,18,20,22):
        k=str(power)
        offsets,entry['bins'][k]=bins(token,power,reference['offsets'][k] if reference else None)
        if reference is None:
            entry['offsets'][k]=offsets
    return entry


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ref=None if args.reference else json.loads((ROOT/'initial-reference.json').read_text())['seeds']
    out=dict(torch=str(torch.__version__),capability=torch.backends.cpu.get_cpu_capability(),seeds={})
    for i in SEEDS:
        key=str(i)
        row=fingerprint(i,None if ref is None else ref[key])
        out['seeds'][key]=row
        if ref:
            r=ref[key]
            matches=[k for k in row['bins'] if r['bins'][k]==row['bins'][k]]
            print(i,'whole',r['init']==row['init'],'cls',r['cls']==row['cls'],'pos',r['pos']==row['pos'],
                  'rest',r['rest']==row['rest'],'matching token grids',matches)
        else:
            for f in (ROOT/'cuda').glob(f'choose-*-{i}.json'):
                assert row['init']==json.loads(f.read_text())['init']
    args.out.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
