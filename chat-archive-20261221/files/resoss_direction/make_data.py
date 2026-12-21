"""Generate independent records for the fixed-trigger GRU comparison.

Run python make_data.py to generate everything. For a partial rebuild,
provide stage names, e.g. python make_data.py learn dev --workers 4.
All records are concatenated in ascending block order. Only test splits
have a separate file containing simulation truth. Domain 2 is unseen in
training and calibration. Its auxiliary sensor reverses polarity for the
whole gap, including the sensor noise.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from simulate import draw, WORK, N, H, np


BLOCK = 2048
# Each value is the first seed and a tuple of sample counts by domain.
PLAN = {
    'learn': (207071, (32768, 32768)),
    'dev': (207075, (12288, 12288)),
    'cal': (207081, (65536, 65536)),
    'test': (207083, (49152, 49152, 24576)),
}


def save(name, arrays):
    temp = WORK / (name + '.building.npz')
    np.savez(temp, **arrays)
    temp.replace(WORK / (name + '.npz'))


def build(task):
    stage, i = task
    first_seed, sizes = PLAN[stage]
    n = sizes[i]
    assert n % BLOCK == 0
    measured = {key: np.empty((n, *shape), np.float64) for key, shape in
                [('a', (N + H,)), ('pre', (N,)), ('pos', ()), ('y', (H,))]}
    if stage == 'test':
        truth = dict(clean=np.empty((n, H)), mirror=np.empty(n, bool),
                     cut=np.empty(n, np.int64), par=np.empty((n, 4)))
    for j in range(n // BLOCK):
        seed = np.random.SeedSequence([first_seed + i, j])
        data, hidden = draw(seed, BLOCK, stress=(i != 0))
        if i == 2:
            data['a'][:, N:] *= -1.
        sl = slice(j * BLOCK, (j + 1) * BLOCK)
        for k in measured:
            assert data[k].dtype == np.float64 and np.isfinite(data[k]).all()
            measured[k][sl] = data[k]
        if stage == 'test':
            for k in truth:
                assert np.isfinite(hidden[k]).all()
                truth[k][sl] = hidden[k]
    if stage == 'test':
        save('truth' + str(i), truth)
    save(stage + str(i), measured)
    print('Saved', stage + str(i), n, 'records', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='*', metavar='learn|dev|cal|test')
    parser.add_argument('--workers', type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    stages = args.stages or list(PLAN)
    if len(set(stages)) != len(stages) or not set(stages).issubset(PLAN):
        parser.error('Specify each of learn, dev, cal, test at most once')
    WORK.mkdir(exist_ok=True)
    tasks = [(s, i) for s in stages for i in range(len(PLAN[s][1]))]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        list(pool.map(build, tasks))
