"""Teacher alternative: additive TV and squared Hellinger angular majorants.

The function central_prices receives only 161 central deterministic response
records, eight precomputed visible gate weights, and 161 known prior masses.
It requires no terminal data. The main routine compares the implementation
to the full field audit at old development inputs, without optimizer fitting.
"""
from common import np, ROOT, save, table
from gateaudit_tv import OLD, GRIDS, components, GUARD
from gateaudit_mix import gate
from gateaudit_high import coefficients
from gate_curve import DESIGN, encode_many, categories
from scipy.stats import spearmanr


def central_prices(F,weights,central_mass,batch=8):
    """Return shape (n,5) arrays; tail equals a per-design scalar.

    core_tv and core_h2 use only the 161 non-clamped terms of the additive
    majorant. Adding tail gives upper bounds on TV and squared Hellinger
    for the full 321-angle model. The 161-grid central price is exactly 0.
    """
    n = len(F)
    assert F.shape==(n,161,38) and weights.shape==(n,8) and central_mass.shape==(161,)
    assert np.all(weights>=0.) and abs(weights.sum(1)-1.).max()<1.e-12
    assert np.all(central_mass>=0.) and 0.<central_mass.sum()<=1.
    tv,h2 = np.zeros((n,5)),np.zeros((n,5))
    for j,m in enumerate(GRIDS[:-1]):
        stencil = coefficients(m,12)[80:241]
        for i in range(0,n,batch):
            u = F[i:i+batch]
            v = stencil@u[:,::160//(m-1)]
            h,t,*_ = components(u.reshape(-1,38),v.reshape(-1,38))
            for out,val in ((h2,h),(tv,t)):
                costs = np.einsum('nmj,nj->nm',val.reshape(len(u),161,8),weights[i:i+batch])
                out[i:i+batch,j] = (1.-GUARD)*(costs@central_mass)
    overhead = (1.-GUARD)*(1.-central_mass.sum())
    return dict(core_tv=tv,core_h2=h2,tail=overhead,tv=tv+overhead,h2=h2+overhead)


def main():
    lookup = lambda values:{(q['group'],int(q['index']),int(q['m'])):q for q in values}
    full = lookup(table('gateaudit_tv_fields'))
    rows = []
    for k in OLD:
        with np.load(ROOT/'curve_teacher_training'/f'{k}_00.npz',allow_pickle=False) as u:
            x = u['X'][:24]
        d = DESIGN[k]
        angles,lp = categories(d)
        z,t = x[:,12:16:2]+1j*x[:,13:16:2],x[:,16:18]
        F = encode_many(z,t,d,angles[80:241])
        out = central_prices(F,gate(x),np.exp(lp[80:241]))
        for i in range(len(x)):
            for j,m in enumerate(GRIDS):
                expected = full[k,i,m]
                gap = max(abs(float(expected['central_'+q])-out[q][i,j])for q in ('tv','h2'))
                rows.append(dict(group=k,index=i,m=m,core_tv=out['core_tv'][i,j],
                                 core_h2=out['core_h2'][i,j],tail=out['tail'],error=gap))
        print(k,len(rows),flush=True)
    assert max(r['error'] for r in rows)<1.e-12
    save('gateaudit_tv_teacher',rows)
    # Retrospective descriptive ranking check only. No model or budget
    # is optimized or selected from the old recorded physical outcomes.
    real = lookup(table('gateaudit_tv_uniform'))
    corr = []
    for m in GRIDS[:-1]:
        keys = [q for q in full if q[-1]==m]
        ordered = lookup(rows)
        y = [float(real[q]['observed'])for q in keys]
        for f in ('first','field','square','core_tv','core_h2'):
            source = ordered if f.startswith('core_') else full
            z = [float(source[q][f])for q in keys]
            corr.append(dict(m=m,label=f,n=len(y),spearman=spearmanr(y,z).statistic))
    save('gateaudit_tv_descriptive',corr)
    print('max error',max(r['error']for r in rows))


if __name__=='__main__':
    main()
