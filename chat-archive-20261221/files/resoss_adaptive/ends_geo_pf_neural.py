"""Fixed small neural student, independent paired experiments with common labels.

The observation frontend and optimizer are the identical existing baseline.
Only the simulation targets, pairing and effective training count change.
The primary comparison uses one smooth posterior draw for each test record,
checked against that record's genuine hard sign. No simulated hidden input
is carried through to deployment.
"""
from common import np,os,sys,time,save,table,ci,ROOT
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust
from posterior_gate import AMP
from period_core import draws
from period_bounded import simulate
from ends_geo_dev import DESIGN
from ends_geo_study import predict as analytic
from ends_geo_bound import reward,gain
from ends_geo_pf_certificate import quality
from ends_layer import extract
import ends_geo_pf_map as transport
import ends_geo_pf_smooth as sm
import ends_data as latent
import ends_network as en

SINGLE=('hard','thermal','sensor','causal','local','implicit','smooth')
PAIRED=('crn','sensorcrn','pair')
CONTROLS=(*SINGLE[:-1],*PAIRED,'skip','ref')
FOUR=('hard','thermal','sensor','causal','crn','sensorcrn','pair')
PRIMARY=tuple('vs_'+k for k in CONTROLS)+tuple('four_'+k for k in FOUR)
METRICS=('auc','accuracy','brier')
CLASSIFIERS=('causal','pair','local','skip','ref')
QUALITY=tuple(a+'_vs_'+k for a in METRICS for k in CLASSIFIERS)
ANALYSIS=tuple(a+'_vs_'+k for a in ('gap','bvar','mse')for k in SINGLE[:4])
DIAG=tuple('diag_'+k for k in SINGLE[1:4]+('smooth','skip','ref','fit','pair'))
CFG=dict(steps=80,bs=128,width=12,lr=.001,wd=.2,penalty=.2,skip=True,aug=0,two=True)
NS=(512,2048)
NTEST=1024
REPS=32

def configure():
    # A separate wheel directory can be supplied when Python, Numba and
    # PyTorch use compatible ABIs but have different environment prefixes.
    if 'ENDPOINT_TORCH_SITE'in os.environ:
        sys.path.append(os.environ['ENDPOINT_TORCH_SITE'])
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print('CPU',torch.__version__,np.__version__,torch.get_num_threads(),flush=True)

def auxiliary(d,y,sign,m,tau,v,rng,include_causal=True):
    n=len(d[0])
    causal=None
    if include_causal:
        p=transport.dual.paired(y,v['slots'],v['x'],d[7],d[8],sign,m,tau)
        causal=np.tanh(p['odd'])
    smooth=np.empty(n)
    mid=time.perf_counter()
    for k in range(0,n,64):
        sl=slice(k,k+64)
        z=transport.chart.prepare(y[sl],m,tau)
        truth={a:b[sl]for a,b in v.items()}
        smooth[sl]=sm.particles(z,rng,truth=truth,sweeps=2,local=True)['label']
    return causal,smooth,mid

def records(i,seed,n,train):
    m,K,c=DESIGN[i];tau=c/K
    t0=time.perf_counter()
    d=draws(n,K,m,seed)
    rng=np.random.default_rng(seed+1)
    y,M,v,sign=transport.anchor(d,m,tau,rng,'prior')
    assert np.all(M==1.) and np.all(sign==v['s'])
    times={}
    t1=time.perf_counter()
    x=extract(y,m,tau)
    t2=time.perf_counter()
    skip=x['mixed']*(AMP*np.sqrt(K)*tau)
    local=analytic('local',y,m,tau)
    t3=time.perf_counter()
    implicit=analytic('implicit',y,m,tau)
    t4=time.perf_counter()
    causal,smooth,mid=auxiliary(d,y,sign,m,tau,v,rng,include_causal=train)
    t5=time.perf_counter()
    scores=dict(skip=skip,local=local,implicit=implicit,
                ref=implicit if c==8.64 else local)
    times.update(draw=t1-t0,extract=t2-t1,local=t3-t2,implicit=t4-t3,
                 causal=mid-t4 if train else 0.,smooth=t5-mid)
    if not train:
        return x,scores,smooth,sign,times
    # Two paths using common random numbers. Recover both sensor and
    # thermal likelihood ratios on the *same* Y as all one-record labels.
    u=latent.endpoints(d,m,tau,features=False)
    mask=sign>0.
    assert np.max(abs(np.where(mask[:,None,None],u['yp'],u['yn'])-y))<1.e-12
    sensor=np.where(mask,u['sp'],u['sn'])
    thermal=np.where(mask,u['hp'],u['hn'])
    targets=dict(hard=sign,thermal=thermal,sensor=sensor,causal=causal,
                 local=np.tanh(local),implicit=np.tanh(implicit),smooth=smooth)
    assert set(targets)==set(SINGLE)
    if max(np.max(abs(q))for q in targets.values())>1.+1.e-10:raise ArithmeticError('Target range.')
    take=slice(n//2)
    p=extract(u['yp'][take],m,tau);a=extract(u['yn'][take],m,tau)
    t6=time.perf_counter()
    z=transport.feedback.bundle(tuple(q[take]for q in d),m,tau,np.random.default_rng(seed+2),
                                kind='average',cap=1.)
    xp=extract(z['p'],m,tau);xa=extract(z['a'],m,tau)
    times.update(two_paths=t6-t5,feedback=time.perf_counter()-t6)
    pairs=dict(p=p,a=a,sp=u['sp'][take],sn=u['sn'][take],xp=xp,xa=xa,
               mass=z['M'],w=z['w'],wneg=z['wneg'],Tp=z['Tp'],Ta=z['Ta'])
    return x,scores,targets,pairs,times

def examples(data,key,n):
    x,_,labels,pairs,_=data
    if key in SINGLE:return en.subset(x,slice(n)),np.ones(n),labels[key][:n],False
    if key=='pair':return en.arrays(pairs,'pair',n//2)
    if key not in PAIRED or n%2:raise ValueError('Invalid paired example.')
    sel=slice(n//2)
    q=en.stack(en.subset(pairs['p'],sel),en.subset(pairs['a'],sel))
    r=np.r_[np.ones(n//2),-np.ones(n//2)]if key=='crn'else np.r_[pairs['sp'][sel],pairs['sn'][sel]]
    return q,np.ones(n),r,True

def train(data,key,n,b,seed):
    x,M,T,paired=examples(data,key,n)
    assert len(M)==len(T)==len(x['mixed'])==n
    assert np.min(M)>=0. and np.max(abs(T)-M)<1.e-10
    return en.neural(x,M,T,b,seed,paired=paired,**CFG)

def export(i,model,m,K,tau,x,truth):
    out=ROOT/f'ends_geo_pf_student_{i}.npz'
    np.savez_compressed(out,m=m,K=K,tau=tau,**model)
    with np.load(out,allow_pickle=False)as d:
        w={k:z.item()if z.ndim==0 else z for k,z in d.items()}
    ref=en.predict(x,w)
    diff=float(np.max(abs(ref-truth)))
    assert diff<1.e-12
    return diff

def deploy(y,model):
    """Return half log odds for observed records using an exported .npz."""
    with np.load(model,allow_pickle=False)as d:
        z={k:v.item()if v.ndim==0 else v for k,v in d.items()}
    if y.shape[1]!=int(z['K']):raise ValueError('Unexpected observation count.')
    return en.predict(extract(y,int(z['m']),float(z['tau'])),z)


def replicate(i,u,dev=False,small=False,receipt=None):
    m,K,c=DESIGN[i];tau=c/K;b=np.sqrt(K)*tau
    seed=3008740000+10000*i+100*u if dev else 3048000000+100000*i+100*u
    sizes=(64,256)if small else NS
    n=sizes[-1];ntest=128 if small else NTEST
    tr=records(i,seed,n,True)
    test,base,rs,hard,timing=records(i,seed+20,ntest,False)
    out=dict(i=i,m=m,K=K,c=c,u=u,seed=seed,n=n,ntest=ntest)
    for k,v in tr[-1].items():out['trainus_'+k]=1.e6*v/n
    for k,v in timing.items():out['testus_'+k]=1.e6*v/ntest
    t=tr[2]
    init=tr[1]['skip']
    plan=en.plan(tr[0],b,skip=True)
    a,_,g=en.design(tr[0],plan)
    w=plan['weight']
    assert np.max(abs(init-w*g))<1.e-10
    inv=np.sum(a*a,axis=1)/(w*w)
    for key,r in t.items():
        gap=gain(r)-reward(init,r)
        err=(r-np.tanh(init))**2
        out['gap_'+key]=gap.mean()
        out['mse_'+key]=err.mean()
        out['bvar_'+key]=np.mean(err*inv)
    for key in SINGLE[1:4]:
        out['diag_'+key]=np.mean((t[key]-t['hard'])*t[key])
    out['diag_smooth']=np.mean((t['smooth']-t['hard'])*t['smooth'])
    for metric in ('gap','mse','bvar'):
        for key in SINGLE[:4]:
            out[metric+'_vs_'+key]=out[metric+'_'+key]-out[metric+'_smooth']
    scores=dict(skip=base['skip'],ref=base['ref'],integral_local=base['local'],integral_implicit=base['implicit'])
    order=(*SINGLE,*PAIRED)
    offset=u%len(order)
    for size in sizes:
        suffix='4' if size!=n else ''
        for key in (*order[offset:],*order[:offset]):
            t0=time.perf_counter()
            fit=train(tr,key,size,b,seed+4)
            t1=time.perf_counter()
            pred=en.predict(test,fit)
            name=key+suffix
            scores[name]=pred
            out['deployus_'+name]=1.e6*(time.perf_counter()-t1)/ntest
            out['fitsec_'+name]=t1-t0
            out['export_'+name]=fit['export']
            if key=='smooth'and size==n and u==0 and not dev:
                export(i,fit,m,K,tau,test,pred)
    for key,p in scores.items():
        out['gain_'+key]=np.mean(reward(p,rs))
        out['hardgain_'+key]=np.mean(reward(p,hard))
        out['maxabs_'+key]=np.max(abs(p))
        if key.endswith('4'):continue
        for pre,r in (('',rs),('hard',hard)):
            for metric,vec in quality(p,r).items():
                out[pre+metric+'_'+key]=vec.mean()
    for key in CONTROLS:
        out['vs_'+key]=out['gain_smooth']-out['gain_'+key]
        out['hardvs_'+key]=out['hardgain_smooth']-out['hardgain_'+key]
    for key in FOUR:
        out['four_'+key]=out['gain_smooth4']-out['gain_'+key]
    for key in CLASSIFIERS:
        for metric in METRICS:
            sign=-1. if metric=='brier'else 1.
            out[metric+'_vs_'+key]=sign*(out[metric+'_smooth']-out[metric+'_'+key])
    for key,p in (('skip',base['skip']),('ref',base['ref']),('fit',scores['smooth']-base['skip']),
                  ('pair',scores['smooth']-scores['pair'])):
        out['diag_'+key]=np.mean((rs-hard)*p)
    for k in (*PRIMARY,*QUALITY,*ANALYSIS,*DIAG):assert k in out
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Invalid neural outputs.')
    if receipt is not None:
        # Used only by the paired node-regression study. The baseline has
        # already been evaluated. No latent arrays are persisted to disk.
        receipt.append((tr[0],t['hard'],t['smooth'],t['local'],test,hard,rs))
    return out

def check():
    rows=[]
    for i in (0,5,7,9,12,17):
        tic=time.perf_counter()
        row=replicate(i,0,dev=True,small=True)
        rows.append(row)
        print('check',i,round(time.perf_counter()-tic,1),
              *[float('%.3g'%row[k])for k in ('gain_smooth','vs_pair','vs_causal','vs_skip','vs_ref')],
              flush=True)
    save('ends_geo_pf_neural_check',rows)

def pilot(*indices):
    for i in indices or (0,1,3,4,6,9,12,15):
        rows=[]
        tic=time.perf_counter()
        for u in range(1,5):
            rows.append(replicate(i,u,dev=True))
        save(f'ends_geo_pf_neural_dev_{i}',rows)
        print('pilot',i,round(time.perf_counter()-tic,1),
              *[float('%.3g'%np.mean([x[k]for x in rows]))for k in
              ('gain_smooth','vs_hard','vs_pair','vs_causal','vs_local','vs_implicit','vs_skip','vs_ref')],
              flush=True)

def run(*indices):
    ids=indices or range(len(DESIGN))
    for i in ids:
        tic=time.perf_counter()
        rows=[]
        for u in range(REPS):
            rows.append(replicate(i,u))
            if (u+1)%4==0:save(f'ends_geo_pf_neural_{i}',rows)
        def stat(k):
            x=np.array([t[k]for t in rows])
            return '%.4g/%.2g'%(x.mean(),x.std(ddof=1)/np.sqrt(len(x)))
        print('done',i,*DESIGN[i],round(time.perf_counter()-tic,1),
              *[stat(k)for k in ('gain_smooth','vs_hard','vs_causal','vs_pair',
                                 'vs_local','vs_implicit','vs_skip','vs_ref')],flush=True)
    if not indices:report()


def report():
    families=dict(primary=PRIMARY,quality=QUALITY,mechanism=ANALYSIS,diagnostic=DIAG)
    assert len(set(sum(families.values(),())))==sum(map(len,families.values()))
    estimates=[];tests=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        rows=table(f'ends_geo_pf_neural_{i}')
        assert len(rows)==REPS
        for j,x in enumerate(rows):
            assert (int(x['i']),int(x['m']),int(x['K']),float(x['c']),int(x['u']))==(i,m,K,c,j)
            assert int(x['n'])==max(NS) and int(x['ntest'])==NTEST
            seed=3048000000+100000*i+100*j
            assert int(x['seed'])==seed
            for offset in (0,1,2,4,5,20,21):
                assert seed+offset not in seeds
                seeds.add(seed+offset)
        with np.load(ROOT/f'ends_geo_pf_student_{i}.npz',allow_pickle=False)as z:
            assert int(z['m'])==m and int(z['K'])==K and float(z['tau'])==c/K
            assert int(z['seed'])==3048000000+100000*i+4
        for key in list(rows[0])[8:]:
            v=np.array([float(x[key])for x in rows])
            assert np.isfinite(v).all()
            if key.startswith('export_'):assert np.max(v)<1.e-5
            mu,lo,hi=ci(v)
            row=dict(i=i,m=m,K=K,c=c,key=key,mean=mu,se=v.std(ddof=1)/np.sqrt(len(v)),
                     lo=lo,hi=hi,n=len(v),wins=int(np.sum(v>0.)),losses=int(np.sum(v<0.)),median=np.median(v))
            estimates.append(row)
            for group,keys in families.items():
                if key not in keys:continue
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                a=int(np.sum(v>0.));b=int(np.sum(v<0.))
                q=binomtest(a,a+b).pvalue if a+b else 1.
                tests.append(dict(**row,family=group,primary=1,p=p,holm=0.,psign=q,holmsign=0.))
    assert len(seeds)==len(DESIGN)*REPS*7
    totals=[]
    for group,keys in families.items():
        subset=[x for x in tests if x['family']==group]
        assert adjust(subset)==len(keys)*len(DESIGN)
        outer=[dict(p=x['psign'],primary=1,holm=0.)for x in subset]
        assert adjust(outer)==len(subset)
        for x,q in zip(subset,outer):x['holmsign']=q['holm']
        assert np.isfinite([x['p']for x in subset]).all()
        for key in keys:
            a=[x for x in subset if x['key']==key and x['holm']<.05]
            b=[x for x in subset if x['key']==key and x['holmsign']<.05]
            t=dict(family=group,key=key,positive=sum(x['mean']>0. for x in a),
                   negative=sum(x['mean']<0. for x in a),null=len(DESIGN)-len(a),
                   signpositive=sum(x['wins']>x['losses'] for x in b),
                   signnegative=sum(x['wins']<x['losses'] for x in b),signnull=len(DESIGN)-len(b))
            totals.append(t)
            print(group,key,*list(t.values())[2:])
    save('ends_geo_pf_neural_estimates',estimates)
    save('ends_geo_pf_neural_tests',tests)
    save('ends_geo_pf_neural_totals',totals)

if __name__=='__main__':
    if sys.argv[1]!='report':configure()
    {'check':check,'pilot':pilot,'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
