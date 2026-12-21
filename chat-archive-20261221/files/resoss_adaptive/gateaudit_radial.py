"""Independent verification of radial controls and paired output budgets.

No parameter fitting. Invert the Gamma(2) survival probability with the
negative-real Lambert W branch. Re-evaluate one archived condition per
group and the complete archived fixed-logit variance summary.
"""
from common import np, table, save
from scipy.special import lambertw, logsumexp
from scipy.integrate import quad_vec
from gateaudit_mix import gate, REF, GROUPS, contrast, adjust
from gateaudit_density import reference
from gate_experts import conditions, bank
from gate_transfer import DESIGN

ALL = 'IJKLMNOQRSTUV'


def radius(u):
    # Given survival probability u, solve (1+t) exp(-t)=u for t>=0.
    t = -1.-lambertw(-u/np.e, -1).real
    assert np.isfinite(t).all() and np.min(t) >= 0.
    return t


def radial_logits(u):
    t = radius(u)
    r = np.array([np.exp(-t)]*4 + [np.exp(-t/.78)/.78**2, np.exp(-t/4.)/16.,
                                 1.5/(1.+t/2.)**4, np.exp(-t)])
    p = r*REF
    g = p/p.sum()
    return np.r_[g,g@g]


def coefficient():
    # Optional numerical estimate of the limiting variance constant.
    # Var((j+U)^1/4) lies between (j+1)^(-3/2)/192 and j^(-3/2)/192 for j>=1.
    x, w = np.polynomial.legendre.leggauss(24)
    u = (x+1.)/2.
    w /= 2.
    stop = 16384
    j = np.arange(1,stop)[:,None]
    v = j**.25 * np.expm1(.25*np.log1p(u/j))
    var = ((v - (v @ w)[:,None])**2 @ w).sum() + 2./75.
    low = 1./(96.*np.sqrt(stop+1.))
    high = 1./(96.*np.sqrt(stop-1.))
    c = 2.*(REF[5]/(384.*REF[6]))**2
    return c*(var+low),c*(var+high)


def limit():
    count = 512
    # Integrate all 512 strata once and aggregate them into coarser equal bins.
    mats = []
    for j in range(count):
        z,e = quad_vec(radial_logits, j/count,(j+1)/count,
                       epsabs=2.e-14,epsrel=1.e-11)
        assert e < 1.e-10
        mats.append(z*count)
    rows = []
    lo, hi = coefficient()
    for item in table('gatevar_limit'):
        m = int(item['M'])
        z = np.reshape(mats,(m,count//m,9)).mean(1)
        mean = z.mean(0)
        v = mean[-1] - mean[:8]@mean[:8]
        strat = np.mean(z[:,8]-np.square(z[:,:8]).sum(1))/m
        err = max(abs(v-float(item['var'])), abs(strat-float(item['strat'])))
        assert err < 1.e-11
        beta = v/(v+strat)
        rows.append(dict(M=m, raw=v, iid=v/m, strat=strat, error=err, best_beta=beta,
                         beta_one_relative=strat/v, best_relative=strat/(v+strat),
                         iid_beta_relative=(1.+m*m*strat/v)/(1.+m)**2,
                         asymptotic_coeff_low=lo, asymptotic_coeff_high=hi,
                         leading_term=.5*(lo+hi)*np.log(m)**7.5/m**2.5))
    save('gateaudit_radial_limit', rows)
    print('limit error',max(r['error']for r in rows),lo,hi,flush=True)


def trial(k):
    d = DESIGN[k]
    key = 4060000000 + 1000000*ALL.index(k)
    n = 512
    z,t = conditions(8,key)
    data = bank(z[:1].repeat(n,0),t[:1].repeat(n,0),d,key+10,special=True,rounding=320)
    rng = np.random.default_rng(key+10+2002)
    direction = rng.standard_normal((n,8,4))
    direction[:,1::2] = -direction[:,::2]
    direction /= np.linalg.norm(direction,axis=2,keepdims=True)
    u = (np.arange(8)+rng.random((n,8)))/8.
    strat = np.sqrt(2.*radius(1.-u))[:,:,None]*direction
    agg = reference(strat+data['u'][:,None],data['u'],data['K'])
    cases = []
    for kind in ('constant','physical'):
        p = REF if kind=='constant' else gate(data['X'])[0]
        def response(raw):
            z = np.exp(raw-logsumexp(raw,b=p,axis=-1,keepdims=True))*p
            return z-p
        grad = response(data['local'])
        iid = grad[:,1]-grad[:,5:].mean(1)
        paired = grad[:,1]-response(agg).mean(1)
        raw = grad[:,0]
        anti = .5*(raw+grad[:,4])
        v = np.expm1(data['X'][0,28])
        a = (8./9.)/(1.+v)
        def cross(x,y):
            u = x-x.mean(0)
            t = y-y.mean(0)
            return np.trace(u.T@t)/(len(u)-1.)
        def var(x):
            return cross(x,x)
        val = dict(group=k,r=0,case=0,seed=key+10,start=kind,h=v,c=a,
                   raw=var(raw),unit=var(raw-iid),constant=var(raw-iid*(8./9.)),
                   anti=var(anti),adapt=var(raw-a*iid),strat=var(raw-a*paired),
                   coupling=cross(raw,iid),control=var(iid),
                   signal=raw.mean(0)@raw.mean(0)-var(raw)/n,sat=(data['peak']>4.).mean())
        cases.append(val)
    return cases


def check_tables():
    rows = table('gateadapt_var_records')
    assert len(rows)==4160
    data = {(u['group'],int(u['r']),int(u['case']),u['start']):u for u in rows}
    assert len(data)==len(rows)
    used = set()
    seeds = set()
    for k in ALL:
        for r in range(20):
            start = 4060000000 + ALL.index(k)*1000000 + 40000*r
            seeds.add(start)
            for i in range(8):
                s = start+10+4000*i
                seeds.update((s,s+1000,s+2002))
                used.add(s)
                for kind in ('constant','physical'):
                    item = data[k,r,i,kind]
                    assert int(item['seed'])==s
                    v = {x:float(item[x]) for x in ('raw','unit','constant','adapt','c','coupling','control','h')}
                    for key,c in [('unit',1.),('constant',8./9.),('adapt',(8./9.)/(1.+v['h']))]:
                        assert abs(v[key]-(v['raw']-2.*c*v['coupling']+c*c*v['control'])) < 1.e-10
    assert len(used)==2080 and len(seeds)==6500
    checks = []
    for k in ALL:
        for item in trial(k):
            prior = data[k,0,0,item['start']]
            err = max(abs(float(prior[t])-float(item[t])) for t in item if t not in ('group','start'))
            item['error'] = err
            assert err < 1.e-9
            checks.append(item)
    save('gateaudit_radial_check',checks)
    print('max replay',max(x['error'] for x in checks),flush=True)
    tests, groups, costs = [], [], []
    for name, members in [('old',GROUPS), ('new',ALL[7:])]+[(x,x) for x in ALL]:
        for kind in ('constant','physical'):
            def col(tag):
                return np.array([np.mean([float(data[k,r,i,kind][tag])
                                           for k in members for i in range(8)]) for r in range(20)])
            for u,v in [('adapt','raw'),('adapt','unit'),('adapt','constant'),
                        ('adapt','anti'),('strat','adapt')]:
                row = dict(group=name,start=kind,first=u,second=v,**contrast(col(v)-col(u)))
                (tests if len(members)>1 else groups).append(row)
            if len(members)>1:
                a,b = col('adapt'), col('anti')
                costs.append(dict(group=name,start=kind,raw=col('raw').mean(),variance=a.mean(),
                                  anti=b.mean(),ratio=a.mean()/(2.*b.mean()),
                                  **contrast(2.*b-a)))
    adjust(costs)
    save('gateaudit_call_budget',costs)
    summary = []
    for target, label in ((tests,'primary'),(groups,'groups')):
        adjust(target)
        prior = table('gateadapt_var_'+label)
        index = {tuple(r[k] for k in ('group','start','first','second')):r for r in prior}
        assert len(index)==len(target)
        for r in target:
            q = index[tuple(r[k] for k in ('group','start','first','second'))]
            err = max(abs(r[a]-float(q[a])) for a in ('delta','lo','hi','wins','losses','p','sign'))
            err = max(err,abs(r['p_holm']-float(q['holm'])),abs(r['sign_holm']-float(q['holm_sign'])))
            assert err < 1.e-9 and int(q['both'])==r['result']
            r['error']=err
            summary.append(r)
    save('gateaudit_radial_stats',summary)
    print('max discrepancy',max(r['error'] for r in summary),flush=True)


if __name__ == '__main__':
    limit()
    check_tables()
