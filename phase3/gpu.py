"""Fallback sweep for queued jobs. Uses existing CIFAR_HOME only. One FP32 backend per panel."""
import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import train as model
from phase3.run import run
from phase3.audit import audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', nargs='*')
    parser.add_argument('--time-batches', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model.DEVICE = 'cpu'
    batch, _, _ = model.data()
    jobs = args.jobs or [f'{a}{i}' for i in range(6701, 6709) for a in 'WR']+['P6701','P6702']
    start = time.monotonic()
    with sdpa_kernel(SDPBackend.MATH):
        for item in jobs:
            arm, seed = item[0], int(item[1:])
            assert arm in ('W', 'R', 'P') and 6701 <= seed <= 6708
            path = args.out/f'choose-{arm}-{seed}.json'
            if path.exists():
                raise FileExistsError(path)
            torch.cuda.reset_peak_memory_stats()
            out = run(seed, arm, time_batches=args.time_batches, device='cuda', target=path, cpu_batch=batch)
            diagnostics = audit(out)
            print('verified', item, 'angle', out['alpha'], 'geometry', diagnostics['geom'],
                  'max_MB', torch.cuda.max_memory_allocated()//2**20,
                  'elapsed', round(time.monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    main()
