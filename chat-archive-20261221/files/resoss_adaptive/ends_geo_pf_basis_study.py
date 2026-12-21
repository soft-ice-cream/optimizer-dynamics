"""Confirmation of physical subspace ablations. See the adjacent protocol."""
from common import np,time,save,table,sys,ci
from period_core import draws
from scipy.stats import ttest_1samp
from paired_stats import adjust
import ends_geo_pf_basis as bas
from ends_geo_pf_readout import fit
import ends_geo_bound_refine as readout
from ends_geo_bound import gain,reward
from ends_geo_dev import DESIGN

METHODS=('resonant','permuted','dct','physical')
PRIMARY=('gap_permuted','gap_dct','eq5','deploy_permuted','deploy_dct',
         'deploy_physical','guard_permuted','guard_dct')
DIAGNOSTICS=tuple('diag_'+m for m in METHODS)

def replicate(i,u,development=False):
    seed=3008710000+10*i if development else 3042000000+100000*i+100*u
    m,K,c=DESIGN[i];tau=c/K;n=256
    rng=np.random.default_rng(seed+1)
    t0=time.perf_counter()
    d=draws(n,K,m,seed)
    y,M,truth,_=bas.anchor(d,m,tau,rng,'prior')
    assert np.all(M==1.)
    f,X=readout.inputs(y,m,tau)
    out=dict(i=i,m=m,K=K,c=c,u=u,seed=seed)
    out['us_observed']=(time.perf_counter()-t0)*1.e6/n
    labels={k:np.empty(n)for k in METHODS}
    costs={k:0. for k in (*METHODS,'common')}
    for j in range(4):
        sl=slice(64*j,64*j+64)
        t0=time.perf_counter()
        state=bas.chart.prepare(y[sl],m,tau)
        v={k:a[sl]for k,a in truth.items()}
        setup=bas.statics(state,v)
        costs['common']+=time.perf_counter()-t0
        # Rotate call order to avoid always charging the same method first.
        a=(j+u)%4
        for key in METHODS[a:]+METHODS[:a]:
            t0=time.perf_counter()
            labels[key][sl]=bas.one(state,v,setup,key)['label']
            costs[key]+=time.perf_counter()-t0
    for k,w in costs.items():out['us_'+k]=1.e6*w/n
    test=labels['resonant']
    for k,r in labels.items():
        out['B_'+k]=np.mean(gain(r)-reward(f,r))
        out['diag_'+k]=np.mean((r-truth['s'])*r)
        vals=np.zeros(4)
        for j in range(2):
            mask=np.arange(n)//128==j
            ix=~mask
            beta,gamma=fit(f[mask],X[mask],r[mask])
            vals[3]+=.5*gamma
            for l,shrink in enumerate((1.,gamma)):
                psi,new=readout.apply(f[ix],X[ix],beta*shrink)
                change=reward(new,test[ix])-reward(f[ix],test[ix])
                vals[l]+=.5*change.mean()
                if not l:
                    hard=truth['s'][ix]
                    vals[2]+=.5*np.mean(reward(new,hard)-reward(f[ix],hard))
        for col,val in zip(('D','guardD','hardD','gamma'),vals):out[col+'_'+k]=val
    for key in METHODS[1:]:
        out['gap_'+key]=out['B_'+key]-out['B_resonant']
        out['deploy_'+key]=out['D_resonant']-out['D_'+key]
        out['guard_'+key]=out['guardD_resonant']-out['guardD_'+key]
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Invalid confirmation row.')
    return out

def check():
    for i in (0,5,9,15):
        t=replicate(i,0,True)
        print('check',i,*[float('%.5g'%t['B_'+x])for x in METHODS],flush=True)

def run(start=0,stop=18):
    for i in range(start,stop):
        rows=[];tic=time.perf_counter()
        for u in range(32):
            rows.append(replicate(i,u))
            if (u+1)%8==0:save(f'ends_geo_pf_basis_{i}',rows)
        avg=lambda k:np.mean([q[k]for q in rows])
        print(i,*DESIGN[i],round(time.perf_counter()-tic,1),
              *[float('%.5g'%avg(k))for k in ('B_resonant','B_permuted','B_dct','B_physical',
                  'deploy_permuted','deploy_dct','guard_permuted','guard_dct')],flush=True)
    if stop==18:report()

def report():
    estimates=[];tests=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        rows=table(f'ends_geo_pf_basis_{i}')
        assert len(rows)==32
        for j,x in enumerate(rows):
            assert (int(x['i']),int(x['m']),int(x['K']),float(x['c']),int(x['u']))==(i,m,K,c,j)
            seed=3042000000+i*100000+j*100
            assert int(x['seed'])==seed
            for offset in (0,1):
                assert seed+offset not in seeds
                seeds.add(seed+offset)
        data={k:np.array([float(t[k])for t in rows])for k in list(rows[0])[6:]}
        ref=data['B_resonant']
        for k,v in data.items():
            assert np.isfinite(v).all()
            mu,lo,hi=ci(v);se=v.std(ddof=1)/np.sqrt(len(v))
            row=dict(i=i,m=m,K=K,c=c,key=k,mean=mu,se=se,lo=lo,hi=hi,
                     n=len(v),wins=int(np.sum(v>0.)))
            estimates.append(row)
            if k in PRIMARY+DIAGNOSTICS:
                tests.append(dict(**row,p=ttest_1samp(v,0.).pvalue,primary=1,holm=0.,
                                  family='primary'if k in PRIMARY else'diagnostic'))
            if k=='gap_physical':
                p=max(ttest_1samp(.05*ref+s*v,0.,alternative='greater').pvalue for s in (-1.,1.))
                tests.append(dict(**dict(row,key='eq5'),p=p,primary=1,holm=0.,family='primary'))
    for family,keys in (('primary',PRIMARY),('diagnostic',DIAGNOSTICS)):
        subset=[q for q in tests if q['family']==family]
        assert adjust(subset)==len(keys)*len(DESIGN)
        for k in keys:
            ss=[q for q in subset if q['key']==k and q['holm']<.05]
            if k=='eq5':print(family,k,'equivalent',len(ss))
            else:print(family,k,sum(q['mean']>0 for q in ss),sum(q['mean']<0 for q in ss))
    save('ends_geo_pf_basis_estimates',estimates)
    save('ends_geo_pf_basis_tests',tests)

if __name__=='__main__':{'check':check,'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
