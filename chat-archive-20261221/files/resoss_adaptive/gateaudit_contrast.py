"""Retrospective comparison of the frozen formulas against the original nets.

Uses already checked aggregate scores for two incrementally different tasks.
No model fitting or new hyperparameters. Paired average over the stated sets.
"""
from common import np, save, table
from gateaudit_mix import GROUPS, NS, contrast, adjust
from gateaudit_transfer import FIELDS

PRIOR = ('pilot','micro')
COMPARE = [('old',GROUPS,'original','local_slow',NS),
           ('new','QRST','pool','slow',(512,8192)),
           ('new','QRST','adaptive','adaptive',(512,8192))]


def main():
    rows = table('gatetrans_runs')
    mapping = {}
    for r in rows:
        key = (r['group'],int(r['r']),r['mode'],int(r['n']),r['key'])
        mapping[key] = np.array([float(r[tag]) for tag in FIELDS])
    assert len(mapping)==len(rows)==20440
    def group(members, mode, n, k):
        return np.mean([[mapping[d,r,mode,n,k] for r in range(20)] for d in members],axis=0)
    main, results = [],[]
    for group_name,members,mode,model,sizes in COMPARE:
        for alternative in PRIOR:
            value = group(members,'adaptive',512,alternative)
            assert np.array_equal(value,group(members,'adaptive',8192,alternative))
            for n in sizes:
                baseline = group(members,mode,n,model)
                delta = value-baseline
                density, binary, *other = delta.T
                mixture = density-binary
                assert np.max(abs(mixture+binary-density))<1.e-13
                for j,field in enumerate((*FIELDS,'pair_mixture')):
                    z = delta[:,j] if j<len(FIELDS) else mixture
                    item = dict(set=group_name,first=alternative,second=model,n=n,field=field,**contrast(z))
                    results.append(item)
                    if ((mode=='original' and field=='logp')
                        or (mode=='pool' and field in ('density','logp'))):
                        main.append(item.copy())
    assert len(main)==14
    adjust(main)
    save('gateaudit_contrast',main)
    save('gateaudit_contrast_all',results)
    for r in main:
        print(r['first'],r['second'],r['n'],r['field'],
              *['%.6f'%(1000.*r[k]) for k in ('delta','lo','hi')],r['result'])


if __name__=='__main__':
    main()
