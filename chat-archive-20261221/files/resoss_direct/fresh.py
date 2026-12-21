"""Independent second-round simulations and observable caches. No policy scoring.

Per domain i (0 nominal, 1 shifted) use one 16000-record draw seeded
206085+i for vdev and one 18000-record draw seeded 206083+i for vtest.
For vcal, concatenate 32 independent draws of 2048 records each in ascending
order of j = 0..31 with SeedSequence([206081+i, j]). Only vtest preserves
the hidden vtruth arrays. obs_v* contains the same b,u as cache.py.
Usage: python fresh.py [dev|cal|test ...] (all splits by default).
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
from simulate import draw, WORK, N, H, np
from policy import propose


def save(name, arrays):
    temp = WORK / (name + '.building.npz')
    np.savez(temp, **arrays)
    temp.replace(WORK / (name + '.npz'))


def records(task):
    stage, i = task
    name = 'v' + stage + str(i)
    if stage == 'cal':
        d = {k: np.empty((65536, *dims)) for k, dims in
             [('a', (N + H,)), ('pre', (N,)), ('pos', ()), ('y', (H,))]}
        for j in range(32):
            block, _ = draw(np.random.SeedSequence([206081 + i, j]), 2048, bool(i))
            for k, x in block.items():
                d[k][j * 2048:(j + 1) * 2048] = x
    else:
        seed, n = {'dev': (206085, 16000), 'test': (206083, 18000)}[stage]
        d, truth = draw(seed + i, n, bool(i))
        if stage == 'test':
            save('vtruth' + str(i), truth)
    save(name, d)
    b = np.empty((len(d['pos']), H))
    u = np.empty_like(b)
    for j in range(0, len(b), 128):
        ix = slice(j, j + 128)
        b[ix], u[ix] = propose(d['a'][ix], d['pre'][ix], d['pos'][ix])
    assert np.isfinite(b).all() and np.isfinite(u).all()
    save('obs_' + name, dict(b=b, u=u))
    print('cached', name, b.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='*', metavar='dev|cal|test')
    stages = parser.parse_args().stages or ['dev', 'cal', 'test']
    if len(set(stages)) != len(stages) or not set(stages) <= {'dev', 'cal', 'test'}:
        parser.error('Specify each of dev, cal, test at most once')
    WORK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(4, 2 * len(stages))) as pool:
        list(pool.map(records, [(stage, i) for stage in stages for i in (0, 1)]))
