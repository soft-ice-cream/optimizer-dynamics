"""Process-local CPU timing. Run after other benchmarks for lower resource contention."""
from time import perf_counter_ns
import json
import platform
from baseline import np, nb, ROOT, infer


def main():
    with np.load(ROOT/'legacy_case.npz') as f:
        ix = np.flatnonzero(f['pos'] == .5)
        a, p = f['a'][ix], f['pre'][ix]
    entries = []
    n_threads = nb.get_num_threads()
    for threads in sorted({1, n_threads}, reverse=True):
        nb.set_num_threads(threads)
        for batch in (1, 64):
            x = np.ascontiguousarray(a[np.arange(batch) % len(ix)])
            pre = np.ascontiguousarray(p[np.arange(batch) % len(ix)])
            for _ in range(5):
                infer(x, pre, .5)
            elapsed = []
            repeats = 101 if batch == 1 else 21
            for _ in range(repeats):
                t = perf_counter_ns()
                infer(x, pre, .5)
                elapsed.append((perf_counter_ns()-t)*1.e-6/batch)
            q = np.percentile(elapsed, [25, 50, 75])
            row = dict(batch=batch, threads=threads, runs=repeats, ms_per_record=q[1], quartiles_ms=[q[0], q[2]])
            entries.append(row)
            print(row, flush=True)
    info = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, numba=nb.__version__,
                nominal_position=.5, warmup=5, readings=entries)
    (ROOT/'timing.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
