"""Independent, NumPy-only exhaustive check using the saved integer tensors.

No import from the training code. Tests nominal, 8-, 6- and 4-bit matrix grids.
The conclusion is about the mathematical network with these fixed coefficients.
Do not use Python -O: assertions are the checks.
"""
from itertools import permutations
from pathlib import Path
import math
import numpy as np

BASE = Path(__file__).resolve().parent / "runs"
UNIT = 16384


def setup(seed, task):
    # Recover the scrambled symbol and class dictionaries from their seed.
    g = np.random.default_rng(seed + 180000)
    all_p = list(permutations(range(5)))
    p = [all_p[i] for i in g.permutation(120)]
    allowed = [v for v in p if task=="full" or sum(i!=v[i] for i in range(5)) <= 2]
    moves = [allowed[i] for i in g.permutation(len(allowed))]
    labels = {v:i for i,v in enumerate(p)}
    pad = p + [tuple(range(5))]
    # Reconstruct output IDs separately for every symbol and possible input state.
    true = np.array([[labels[tuple(map(s.__getitem__,a))] for s in pad] for a in moves])
    return true


def check(c,w,true):
    assert c.shape==(121,12) and w.shape==(len(true),12,12)
    assert c.dtype==np.int64 and w.dtype==np.int64
    assert int(c.min())>=-2*UNIT and int(c.max())<=2*UNIT
    assert int(w.min())>=-8*UNIT and int(w.max())<=8*UNIT
    assert int(np.max(np.sum(c**2,axis=-1)))*10000 <= UNIT**2*10201
    assert int(np.max(np.sum(w**2,axis=(1,2)))) <= UNIT**2*64
    # Scores can be accumulated in int64. Multiply by ten after casting to int.
    assert 2 * 12**2 * 2 * 8 * 2 * UNIT**3 < 2**63
    # Different multiplication order from track.py.
    scores = c @ (w @ c[:120].T)
    assert (scores.argmax(axis=2)==true).all()
    top_two = np.partition(scores,-2,axis=2)[:,:,-2:]
    margin = int(np.min(top_two[:,:,1]-top_two[:,:,0]))
    assert margin*10 >= UNIT**3
    return margin


def main():
    if not __debug__:
        raise RuntimeError("Re-run without -O so that certificate assertions are active.")
    total=0
    for task in ["swaps","full"]:
        for bits in [0,8,6,4]:
            gaps=[]
            for seed in range(42,52):
                true=setup(seed,task)
                with np.load(BASE / f"{task}_{seed}.npz",allow_pickle=False) as data:
                    c,w = data["c"],data["w"]
                if bits:
                    limit=(1<<(bits-1))-1
                    step=np.maximum(1,np.ceil(abs(w).max(axis=(1,2),keepdims=True)/limit)).astype(np.int64)
                    # Exact round-to-nearest with ties to even, not floating rounding.
                    q,r=np.divmod(abs(w),step)
                    q += ((2*r>step)|((2*r==step)&(q%2==1))).astype(np.int64)
                    assert q.max()<=limit
                    w=np.sign(w)*q*step
                gaps.append(check(c,w,true)/UNIT**3)
                total+=true.size
            print(task,bits or "base","min margin",min(gaps),"PASS")
    score_margin=.1-2.02*(8*.001+.02)
    return_bound=2.02*119*math.exp(-512*score_margin)
    contraction=512*8*2.02*return_bound
    assert return_bound < .001 and contraction < 1
    print(total,"(model, symbol, state) checks. Radius and Lipschitz bounds:",
          return_bound,contraction)
    print("Union bound at one million steps for N(0, 0.002^2 I12) post-map noise:",
          1e6*math.exp(-50)*sum(50**k/math.factorial(k) for k in range(6)))


if __name__=="__main__":
    main()
