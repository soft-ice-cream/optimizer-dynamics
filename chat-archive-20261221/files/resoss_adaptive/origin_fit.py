"""Fixed architecture, independently paired training in the hidden-initial-state trial."""
from origin_plan import *
import origin_net as net
MAIN='origin'
REF=('joint','oldall','incumbent','reduced','teacher','rb8','hard8','analytic')
OTHER=('minimum','old','oldjoint','all_own','sensor','naive','heat','fixed','weak','oldteacher')
def options(key,n=2048,steps=180,scale=False):
    return dict(key=key,n=n,steps=steps,scale=scale)
SPECS={k:options(k) for k in (MAIN,*REF[:5],*OTHER)}
SPECS.update(rb8=options('rb',8192,280),hard8=options('hard',8192,120,True),
             hard=options('hard'),hard8Long=options('hard',8192,280),hard8Short=options('hard',8192,60,True),
             rb4=options('rb',4096),rb8Short=options('rb',8192,120,True),originShort=options('origin',2048,90),
             originScaled=options('origin',scale=True),teacherScaled=options('teacher',scale=True))
NAMES=[*SPECS,'analytic']
def train(c):
    import torch
    t=read_data(c,True)
    s=seed(*c)+5000
    bag=dict(m=c[0],i=c[1],u=c[2],seed=s,torch=str(torch.__version__),keys=np.array(NAMES))
    for key in np.random.default_rng(s+17).permutation(list(SPECS)).tolist():
        ts=time.perf_counter()
        options=SPECS[key]
        cfg=net.fit(t,seed=s,**options)
        ids=np.random.default_rng(s+1).integers(options['n'],size=(options['steps'],128))
        cfg.update(seconds=time.perf_counter()-ts,unique=len(np.unique(ids)))
        bag[key]=cfg
    dump(models(*c),bag)
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    assert 0<=worker<total
    for j,c in enumerate(CASES):
        if j%total!=worker or not sample(*c).exists() or models(*c).exists():continue
        t=time.perf_counter()
        train(c)
        print(j,c,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
