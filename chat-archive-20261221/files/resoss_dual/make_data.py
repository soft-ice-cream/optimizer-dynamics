"""Generate independent paired datasets with an additional mixture or a duplicate.

Run python make_data.py to generate everything. For a partial rebuild,
provide stage names, e.g. python make_data.py learn dev --workers 4.
All records are concatenated in ascending block order, with hidden information
in separate truth_NAME.npz files. Domain 2 is unseen in training and calibration.
Only a and its replicate dup reverse polarity in the gap, including noise.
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
    'learn': (208071, (32768, 32768)),
    'dev': (208075, (12288, 12288)),
    'nodecal': (208087, (65536, 65536)),
    'nodetest': (208089, (24576, 24576)),
    'cal': (208081, (65536, 65536)),
    'test': (208083, (49152, 49152, 24576)),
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
                [('a', (N + H,)), ('pre', (N,)), ('pos', ()), ('y', (H,)),
                 ('w', (H,)), ('dup', (H,))]}
    truth = dict(clean=np.empty((n, H)), mirror=np.empty(n, bool),
                 cut=np.empty(n, np.int64), par=np.empty((n, 4)),
                 bstar=np.empty((n, H)), z=np.empty((n,H)))
    for j in range(n // BLOCK):
        seed = np.random.SeedSequence([first_seed + i, j])
        data, hidden = draw(seed, BLOCK, stress=(i != 0), node=stage.startswith('node'))
        if i == 2:
            data['a'][:, N:] *= -1.
            data['dup'] *= -1.
        sl = slice(j * BLOCK, (j + 1) * BLOCK)
        for k in measured:
            assert data[k].dtype == np.float64 and np.isfinite(data[k]).all()
            measured[k][sl] = data[k]
        for k in truth:
            assert np.isfinite(hidden[k]).all()
            truth[k][sl] = hidden[k]
    save('truth_' + stage + str(i), truth)
    save(stage + str(i), measured)
    print('Saved', stage + str(i), n, 'records', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='*', metavar='learn|dev|cal|test|nodecal|nodetest')
    parser.add_argument('--workers', type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    stages = args.stages or list(PLAN)
    if len(set(stages)) != len(stages) or not set(stages).issubset(PLAN):
        parser.error('Specify each of learn, dev, cal, test, nodecal, nodetest at most once')
    WORK.mkdir(exist_ok=True)
    tasks = [(s, i) for s in stages for i in range(len(PLAN[s][1]))]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        list(pool.map(build, tasks))
