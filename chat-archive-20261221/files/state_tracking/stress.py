"""Post-training quantization stress test. Run after track.py, no re-training.
Only operation matrices are rounded to a low-bit grid. Codes stay unchanged.
The forward arithmetic is float64. This is not a low-bit runtime benchmark.
"""
from pathlib import Path
import numpy as np
import torch
from track import (certify, evaluate, generate, observed, oracle, save,
                   LENGTHS, SEEDS, TASKS, NTEST)


def quantize(w,bits):
    # One positive scale per matrix. Integer units of the 2^-14 base grid.
    limit = 2**(bits-1)-1
    step = np.maximum(1,(abs(w).max((1,2),keepdims=True)+limit-1)//limit)
    indexes = np.rint(w/step).astype(np.int64)
    assert abs(indexes).max() <= limit
    return step*indexes


def main():
    root = Path(__file__).resolve().parent/"runs"
    torch.set_num_threads(1)
    results = []
    proof = []
    for task,n in TASKS.items():
        for seed in SEEDS:
            with np.load(root / f"{task}_{seed}.npz",allow_pickle=False) as ck:
                c,w = ck["c"],ck["w"]
            tr = observed(*generate(task,seed,n,32,1))
            gt = oracle(task,seed)
            # Fresh sequences, identical for all rounding levels and methods.
            xx,yy = generate(task,seed,NTEST,max(LENGTHS),3)
            for b in (8,6,4):
                low = quantize(w,b)
                base = dict(task=task,seed=seed,ntest=NTEST,bits=b)
                check = certify(c,low,gt,tr)
                proof.append(dict(**base,**check))
                scores = []
                for mode in ("norm","soft","hard"):
                    row = dict(**base,mode=mode,**evaluate(c,low,xx,yy,mode))
                    results.append(row)
                    scores.append(row["final_512"])
                print(task,seed,b,"norm/soft/hard",*scores,"gap",round(check["min_gap"],4))
    save(root/"quantized.csv",results)
    save(root/"quantized_certificates.csv",proof)


if __name__=="__main__":
    main()
