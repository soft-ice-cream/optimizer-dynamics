"""Frozen paired-record study. Visible records enter learning, not latent paths."""
from rotorx_pair_learn import *
from scipy.stats import binomtest
from rotorx_report import holm,confidence
CASES=(('white',.01),('white',.2),('colored',.001),('colored',.01),('colored',.05),('colored',.2),
       ('window',.05),('window',.2),('swap',.05),('swap',.2),('mismatch',.05),('bounded',.05))
SIZES=(512,4096)
RUNS=48
NETS=('sphere_cv','sphere_lags','sphere_power','sphere_all','phase','second_all','channel_cv')
CLASSICAL=('zero','single','phase','phase_all','second','second_all','second_plugin_all',
           'sphere_classical','sphere_symmetric','sphere_power','sphere_lags','sphere_all',
           'channel_cv','plugin_cv','plain_sphere_all','quotient_sphere_all','net_sphere_cv','net_sphere_lags')
NEURAL=('sphere_cv','net_sphere_lags','net_sphere_power','net_sphere_all','net_phase','net_second_all','net_channel_cv')
assert len(CLASSICAL)==18 and len(NEURAL)==7
ASSIGN={'sphere_cv':CLASSICAL,'net_sphere_cv':NEURAL}
def source(count,j,i):return 2315000000+10000*j+1000*SIZES.index(count)+i
def location0(n,j):return SAVE/f'pair_trial_{n}_{j}.npz'
def train(n,j):
    dest=location0(n,j)
    if dest.exists():return
    law,scale=CASES[j]
    t=time.perf_counter()
    rows=[]
    for i in range(RUNS):
        seed=source(n,j,i)
        items=trial(n,j,law,scale,seed,2*(i%2)-1,NETS)
        names=[r['key']for r in items]
        if i==0:expected=names
        assert names==expected
        rows.append([[float(r[k])if r[k]!=''else np.nan for k in ('risk','mae','bias','slope','curvature','rhs','negative')]for r in items])
    raw=np.asarray(rows)
    assert np.isfinite(raw[:,:,:4]).all()and np.max(raw[:,:,0])<=1.
    archive(dest,dict(values=raw,keys=names,n=n,case=j,law=law,scale=scale,
        seeds=[source(n,j,i)for i in range(RUNS)],seconds=time.perf_counter()-t),True)
    print(n,j,law,scale,round(time.perf_counter()-t,1),flush=True)
def run():
    for n in SIZES:
        for j in range(len(CASES)):train(n,j)
def report():
    cases=[];means=[];tests={k:[]for k in ASSIGN}
    for n in SIZES:
        for j,(law,scale) in enumerate(CASES):
            z=load(location0(n,j))
            assert int(z['case'])==j and int(z['n'])==n and str(z['law'])==law and float(z['scale'])==scale
            names=list(z['keys']);raw=z['values']
            assert raw.shape==(RUNS,len(names),7)and len(set(names))==len(names)
            seed=z['seeds']
            params=dict(n=n,case=j,law=law,scale=scale)
            scores=raw[:,:,0]
            for i,k in enumerate(seed):
                assert source(n,j,i)==k
                cases.append(dict(**params,seed=k,sign=2*(i%2)-1,**dict(zip(names,scores[i]))))
            for key in names:
                a=raw[:,names.index(key)]
                vals={}
                for h,s in enumerate(('risk','mae','bias','slope','curvature','rhs','negative')):
                    if h==3:vals['slope_correct']=np.mean(a[:,h]*(2*(np.arange(RUNS)%2)-1)>0.)
                    else:vals[s]=np.mean(a[:,h])if np.isfinite(a[:,h]).all()else''
                v=a[:,0]
                means.append(dict(**params,key=key,runs=RUNS,**vals,risk_sd=v.std(ddof=1),median=np.median(v),
                          high=np.quantile(v,.95),risk_plus=v[1::2].mean(),risk_minus=v[::2].mean(),seconds=float(z['seconds'])))
            for label,options in ASSIGN.items():
                a=scores[:,names.index(label)]
                for k in options:
                    b=scores[:,names.index(k)]
                    delta=b-a;lo,hi=confidence(delta)
                    wins=int((delta>0.).sum());losses=int((delta<0.).sum())
                    p=binomtest(wins,wins+losses).pvalue if wins+losses>0 else 1.
                    tests[label].append(dict(**params,key=label,other=k,runs=RUNS,mean=a.mean(),alt=b.mean(),
                              delta=delta.mean(),percent=100.*delta.mean()/b.mean(),wins=wins,losses=losses,
                              lo=lo,hi=hi,p=p,holm='',direction=''))
    write('pair_scores',cases);write('pair_means',means)
    for name,v in tests.items():
        holm(v)
        for a in v:
            s=int(np.sign(a['wins']-a['losses']))
            a['direction']='uncertain'if a['holm']>=.05 else ('discordant'if s*a['delta']<=0. else 'win'if s>0 else'loss')
        print(name,len(v),{k:sum(r['direction']==k for r in v)for k in ('win','loss','discordant','uncertain')},flush=True)
        write('pair_'+name+'_contrasts',v)
if __name__=='__main__':
    if 'report'not in sys.argv:run()
    report()
