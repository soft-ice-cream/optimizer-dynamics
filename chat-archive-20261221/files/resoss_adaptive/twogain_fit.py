"""Fixed two-gain trials. Keep the data, training and test phases separate."""
from twogain_plan import *
import twogain_net as net2
import duo_challenger_newton as nt
MAIN='full'
REF=['minimum','frozen','flow','band','light','thermal','local4','hard','hard4','hard8','rb','rb4','rb8',
     'analytic','unlimited','linear']
SECOND=[('light4',k) for k in ('full','hard8','rb8','light','thermal4')]+[
    ('full','noband'),('unlimited','bridge'),('bridge24','original')]
assert len(REF)==16 and len(SECOND)==8
def spec(k,n=N,steps=180,field='band',limit=48.,update=True,**kwargs):
    return dict(k=k,n=n,steps=steps,field=field,limit=limit,update=update,**kwargs)
SPECS={k:spec(k)for k in ('full','minimum','frozen','flow','band','light','thermal','local4','hard','rb',
                            'oldmin','known','partial','approx')}
SPECS.update(hard4=spec('hard',4096),hard8=spec('hard',8192),rb4=spec('rb',4096),rb8=spec('rb',8192,300),
             light4=spec('light',4096),thermal4=spec('thermal',4096),
             noband=spec('full',field='bridge'),rb8short=spec('rb',8192),hard8long=spec('hard',8192,300),
             fullshort=spec('full',steps=96),light4short=spec('light',4096,96),
             fullsoft=spec('full',steps=150,lr=.001),fullwide=spec('full',steps=240,width=32),
             oldnet=spec('local4',field='old',limit=24.,update=False,nodes=18))
CLASSIC={2048:[('linear','full',.015),('originalC','local4',.015),('linearH','full',.05)],
          8192:[('linRB8','rb',.015),('linH8','hard',.05)]}
GROUPS={('band',48.):[k for k,z in SPECS.items()if z['field']=='band']+['analytic'],
        ('bridge',48.):['noband'],('bridge',0.):['bridge'],('bridge',24.):['bridge24'],
        ('old',24.):['original','oldnet'],('band',0.):[k[0]for w in CLASSIC.values()for k in w]+['unlimited']}
NAMES=sum(GROUPS.values(),[])
assert len(NAMES)==len(set(NAMES))==len(SPECS)+10
def train_model(tr,model,s):
    z=SPECS[model].copy()
    kind=z.pop('field');k=z.pop('k')
    v=variant(tr,kind)
    cfg=net2.fit(v,s,k,**z)
    cfg['field']=kind
    return cfg
def fit(m,u):
    import torch
    tr=data(m,u)
    s=seed(m,u)+5000
    out=dict(m=m,u=u,key=np.array(NAMES),seed=s,torch=str(torch.__version__))
    for name in np.random.default_rng(s+313).permutation(list(SPECS)):
        name=str(name);start=time.perf_counter()
        cfg=train_model(tr,name,s)
        cfg.update(seconds=time.perf_counter()-start)
        out[name]=cfg
    z=variant(tr)
    for n,config in CLASSIC.items():
        out.update(nt.solve_case(z,n,config))
    dump(model_path(m,u),out)
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    for i,(m,u)in enumerate(CASES):
        if i%total!=worker or model_path(m,u).exists()or not sample_path(m,u).exists():continue
        start=time.perf_counter()
        fit(m,u)
        print(i,m,u,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
