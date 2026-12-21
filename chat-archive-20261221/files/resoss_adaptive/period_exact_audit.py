"""Local second-order labels and remaining conditional-variance experiment.

Only period_core.draws supplies the inputs. period_core.physical is read only
as the object of the audit and never supplies a value to the exact calculator.
All saved outputs start with results/period_exact.
"""
import period_exact as pe
from period_exact import np
import period_core as pc
import json
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent/"results"
TAU = .72
SIZES = (12,24,48,96)
SAMPLES = (256,512,1024)
BATCH = 128


def derive(m, k, repeat):
    seed = 1461000000+100000*m+10000*SIZES.index(k)+repeat
    d = pc.draws(BATCH, k, m, seed)
    y, a = pe.stats(d, m)
    labels = pe.from_steps(a)
    h, D, f, U, c, Z, e, T, v, ed, b, V = a.transpose(2,0,1)
    # Residuals of the diagonal terms. All off-diagonal products of H
    # have already been integrated in exact1 and hybrid.
    j = h*h-D-T
    cv = f*f-U-c*c+Z
    jh = j-cv
    path = h.sum(1)
    phi = path**2-D.sum(1)
    bridge1 = path-f.sum(1)+c.sum(1)
    bridge2 = phi-f.sum(1)**2+U.sum(1)+c.sum(1)**2-Z.sum(1)
    observed, stat, aux = pc.physical(d, m)
    close = {
        "Y": abs(y-observed).max(),
        "path": abs(path-stat[:,0,0]).max(),
        "path2": abs(phi-stat[:,0,1]).max(),
        "bridge": abs(bridge1-stat[:,3,0]).max(),
        "bridge2": abs(bridge2-stat[:,3,1]).max(),
        "first": abs(labels[:,0]-stat[:,4,0]).max(),
        "first_hybrid": abs(labels[:,0]-stat[:,5,0]).max(),
        "exact1_second": abs(labels[:,1]+j.sum(1)-stat[:,4,1]).max(),
        "hybrid_second": abs(labels[:,1]+jh.sum(1)-stat[:,5,1]).max(),
        "endpoints": abs(b.sum(1)-aux[:,4]).max(),
        "endpoints_var": abs(V.sum(1)-aux[:,5]).max(),
        "frozen_mean": abs(c.sum(1)-aux[:,6]).max(),
        "frozen_var": abs(Z.sum(1)-aux[:,7]).max(),
        "cond_first_frozen": abs((U-Z).sum(1)-aux[:,10]).max(),
    }
    if max(close.values()) > 1.e-7:
        raise ArithmeticError((m, k, seed, close))
    raw1 = h-e
    adj1 = raw1-f+c
    diagnostics = {
        # Mean sum of squared per-period residuals is the target E Var(.|G).
        "exact1": np.sum(j*j, axis=1),
        "hybrid": np.sum(jh*jh, axis=1),
        "first_path": v.sum(1),
        "first_bridge": (adj1**2).sum(1),
        "frozen_path": (U-Z).sum(1),
        "control2": (4*c*c*(U-Z)+2*(U-Z)**2).sum(1),
        "exact1_no_first": np.sum(j[:,1:]**2, axis=1),
        "hybrid_no_first": np.sum(jh[:,1:]**2, axis=1),
        # Full-record residuals are secondary paired checks.
        "raw1_observed": raw1.sum(1)**2,
        "bridge1_observed": adj1.sum(1)**2,
        "exact1_observed": j.sum(1)**2,
        "hybrid_observed": jh.sum(1)**2,
        "control2_observed": (cv**2).sum(1),
        "path2_observed": (phi-labels[:,1])**2,
        "bridge2_observed": (bridge2-labels[:,1])**2,
        "exact1_error": j.sum(1),
        "hybrid_error": jh.sum(1),
        "first_error": path-labels[:,0],
        "first_score": labels[:,0],
        "second_score": labels[:,1],
        "first_score_sq": labels[:,0]**2,
        "second_score_sq": labels[:,1]**2,
        "smoothed_variance_gap": (v.sum(1) + labels[:,0]**2 - path**2),
        "first_orthogonality": (path-labels[:,0])*labels[:,0],
        "second_orthogonality": (phi-labels[:,1])*labels[:,1],
        "exact1_orthogonality": j.sum(1)*labels[:,1],
        "hybrid_orthogonality": jh.sum(1)*labels[:,1],
    }
    return diagnostics,close


def save(name, rows):
    with (ROOT/("period_exact_"+name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summaries(bank):
    summaries, slopes = [], []
    for n in SAMPLES:
        for m in (1,2,3):
            for k in SIZES:
                cols = bank[m,k]
                for key, series in cols.items():
                    a = series[:n]
                    avg, se = float(a.mean()), float(a.std(ddof=1)/np.sqrt(n))
                    summaries.append(dict(m=m,K=k,eps=TAU/k,n=n,key=key,mean=avg,se=se,
                                          low=avg-1.96*se,high=avg+1.96*se))
            X = np.log(TAU/np.array(SIZES))
            weights = (X-X.mean())/np.sum((X-X.mean())**2)
            names = ["first_path", "first_bridge", "frozen_path", "control2", "exact1", "hybrid",
                     "exact1_no_first", "hybrid_no_first", "exact1_observed", "hybrid_observed"]
            raw = np.stack([np.stack([bank[m,k][name][:n] for name in names],1) for k in SIZES])
            means = raw.mean(1)
            estimates = weights@np.log(means)
            # Stratified bootstrap. Resample whole trajectories, retaining all
            # periods and paired variants of each trajectory. Different K use
            # independent simulations and independent bootstrap indices.
            reps = 2000
            seed = 1468000000+10000*m+n
            g = np.random.default_rng(seed)
            stars = np.zeros((reps,len(names)))
            for i, (w,b) in enumerate(zip(weights,raw)):
                for a in range(0,reps,100):
                    inds = g.integers(n,size=(100,n))
                    stars[a:a+100] += w*np.log(b[inds].mean(1))
            names += ["hybrid_minus_exact1"]
            est = np.append(estimates,estimates[5]-estimates[4])
            stars = np.column_stack([stars,stars[:,5]-stars[:,4]])
            lo,hi = np.quantile(stars,[.025,.975],axis=0)
            for j,name in enumerate(names):
                slopes.append(dict(m=m,n=n,key=name,slope=est[j],lo=lo[j],hi=hi[j],
                                   replicates=reps,boot_seed=seed))
    save("means",summaries)
    save("slopes",slopes)
    return summaries,slopes


def main():
    bank, errors = {}, {}
    start = time.perf_counter()
    for m in (1,2,3):
        for k in SIZES:
            blocks = []
            for b in range(SAMPLES[-1]//BATCH):
                vals, err = derive(m,k,b)
                blocks.append(vals)
                for tag,w in err.items():
                    errors[tag] = max(errors.get(tag,0.),w)
            v = {name:np.concatenate([x[name] for x in blocks]) for name in blocks[0]}
            bank[m,k] = v
            print(m,k,"exact1",v["exact1"].mean(),"hybrid",v["hybrid"].mean(),
                  "time",round(time.perf_counter()-start,1),flush=True)
    np.savez_compressed(ROOT/"period_exact_records.npz",
                        **{f"m{m}_k{k}_{key}":a for (m,k),z in bank.items() for key,a in z.items()})
    summary, slopes = summaries(bank)
    matched = [x for x in slopes if x["n"]==SAMPLES[-1] and x["key"] in ("exact1","hybrid")]
    info = dict(duration=TAU, periods=list(SIZES), records_per_cell=SAMPLES[-1], block=BATCH,
                records=3*len(SIZES)*SAMPLES[-1], windows=3*sum(SIZES)*SAMPLES[-1],
                seed_formula="1461000000+100000*m+10000*index(K)+block (zero based)",
                comparison_max_abs=errors, slopes=matched,
                interpretation="Conditional residual variance conditions on all endpoints, clocks, parameters, Y.")
    (ROOT/"period_exact_audit.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",
                                                 encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
