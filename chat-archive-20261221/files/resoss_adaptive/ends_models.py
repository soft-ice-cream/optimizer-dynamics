"""Locked student training. No test set loaded."""
from ends_learn import *
PRIMARY=('hard','hard8','rb','rb8','crn','crn4','crn_sensorRB','origin','expert','plug','cheap','direct')
MECH=('anchor','thermal','nopush','pair_hard','single','alice')
REF=('plug','cheap','direct','linear','old','external')
ADDED=('pair_half','crn_rb','joint','cheap_distill')
PAIRS=[('net_pair',k)for k in ('ridge_pair','distill_deep','old')]
FAMILIES=('ridge','net')
SPEC={}
for kind in FAMILIES:
    for k in ['pair',*PRIMARY[:9],*MECH,*ADDED]:
        cfg=r(2.,1) if kind=='ridge' else f()
        key={'hard8':'hard','rb8':'rb','crn4':'crn','cheap_distill':'cheap'}.get(k,k)
        SPEC[kind+'_'+k]=dict(key=key,N=COST*{'hard8':4,'rb8':4,'crn4':2}.get(k,1),**cfg)
SPEC.update(distill_deep=dict(key='expert',N=COST,**PILOT_SPECS['deep']))
NAMES=list(SPEC)+list(REF)
def references(kind,a):return [(kind+'_pair',k if k in REF else kind+'_'+k)for k in a]
PLANS={'fixed':sum([references(k,PRIMARY)for k in FAMILIES],[]),
    'mechanism':sum([references(k,MECH)for k in FAMILIES],[]),'additional':PAIRS}
assert [18*len(w)for w in PLANS.values()]==[432,216,54]
assert all(x in NAMES and y in NAMES for z in PLANS.values()for x,y in z)
CASES=[(i,j) for j in range(24)for i in range(18)]
def model_path(i,j):return trial(i,j,False,'models')
def training_path(i,j):return trial(i,j,False,'train_cache')
def score_path(i,j):return trial(i,j,False,'scores')
def gettr(i,j):
    v=read_trial(i,j,False,'train_cache')
    if 'wneg'not in v or 'anchorp'not in v:raise ValueError('Needs new generation')
    return v
def fit(i,j,store=True):
    import torch
    K,m,la=SETTINGS[i];s=seed(i,j,False)
    tr=gettr(i,j)
    models=dict(runseed=s,case=i,version=str(torch.__version__),names=np.array(NAMES))
    b=la/np.sqrt(K)
    for name in np.random.default_rng(s+6491).permutation(list(SPEC)):
        cfg=SPEC[name]
        start=time.perf_counter()
        c=train(tr,b=b,s=s+6000,**cfg)
        c.update(seconds=time.perf_counter()-start)
        if not (abs(c['weight_mean']-1.)<.15 and np.isfinite(c['scale'])):raise ArithmeticError((i,j,name,c['weight_mean']))
        models[str(name)]=c
    for group in ('main',*DROP.keys()):
        d=tr if group=='main' else tr[group+'l']
        info=d['diag'if group=='main'else'info']
        w=d['w'];a=d['wneg']
        M=d['mass'if group=='main'else'M']
        assert abs(a+w-1.).max()<1.e-13 and min(a.min(),w.min())>=0.
        models['diag_'+group]=dict(cap_rate=np.mean(info[:,5]>0.),per_period=info[:,5].mean()/K,
          cap_max=info[:,4].max(),minw=min(a.min(),w.min()),mass=M.mean(),minmass=M.min(),maxmass=M.max(),
          second=np.mean(M*(w*d['Tp']**2+a*d['Ta']**2))/(AMP*b)**2,
          e=info[:,1].mean()/b**2,sensor=d['diff'if group=='main'else'shift'].mean()/(AMP*b)**2)
    if store:dump(model_path(i,j),models)
    return models
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    for p,(i,j)in enumerate(CASES):
        if p%total!=worker or model_path(i,j).exists() or not training_path(i,j).exists():continue
        start=time.perf_counter()
        x=fit(i,j)
        print(p,i,j,round(time.perf_counter()-start,3),round(x['diag_main']['cap_rate'],3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
