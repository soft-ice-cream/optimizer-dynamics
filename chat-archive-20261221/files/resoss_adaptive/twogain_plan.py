"""Fresh physical folds for the two-gain radial and angular calibration experiment."""
from common import *
from period_store import dump,load
from twogain_data import K,TAU,N,TEST,LARGE,AMP
import twogain_band as band
import twogain_data as dev
R=24
CASES=[(m,u)for u in range(R)for m in (1,2,3)]
def seed(m,u):return dev.seed(m,u,False)
def sample_path(m,u):return ROOT/'twogain_cache'/f'experiment_{m}_{u:02d}.npz'
def model_path(m,u):return ROOT/'twogain_models'/f'fit_{m}_{u:02d}.npz'
def score_path(m,u):return ROOT/'twogain_scores'/f'test_{m}_{u:02d}.npz'
def data(m,u,train=True):
    p='tr_'if train else'te_'
    z={k[len(p):]:v for k,v in load(sample_path(m,u)).items()if k.startswith(p)}
    assert int(z['seed'])==seed(m,u)+(0 if train else 12000)
    if not train:assert set(z)=={'theta','m','tau','y','raw','seed'}
    return z

def charges(d,m,t,mode='all',validate=False):
    import duo_physics as ph
    import duoinit_light as ff
    import duoinit_core as ic
    import duoinit_fastlaw as fn
    import duoinit_stable as it
    import duo_moments as mom
    import duo_obs as obs
    import twogain_mills as fm
    if mode in ('test','rb','hard'):
        y,e=ph.labels(d,m,t,fast=True)
        out={}if mode=='test'else dict(label_hard=mom.poly(t/AMP))
        if mode=='rb':out['label_rb']=mom.raw_integral(t,e['path'],e['energy'])
        return y,out
    fs=mode in ('all','full')
    lite=mode in ('all','fast','light')
    if not lite and not fs:raise KeyError(mode)
    if fs:y,e=ic.labels(d,m,t,details=True)
    if lite:
        z,f=ff.labels(d,m,t,mode='joint',details=True,include_reduced=False)
        if fs and abs(y-z).max()>1.e-9:raise ArithmeticError('simulator mismatch')
        if not fs:y=z
    law=fn.static_law(d,m,y)
    est=fm.estimates(d,m,y,moving=True)
    shifted=fm.tilt(law,est)
    B,T=it.gate(shifted,shifted['H'])
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    r,a,D=fm.field(x,t,est)
    out={}
    correction=lambda q:ic.contract(q,r+a,D)
    project=lambda q:mom.correct(t,q,B,4)
    if fs:
        H=e['minimum']
        raw=H+correction(e['initial_qp'])
        out.update(full=project(raw))
    if lite:
        fast=f['joint']+correction(f['initial_qp'])
        out.update(light=project(fast))
    if mode in ('light','full'):return y,{'label_'+k:v for k,v in out.items()}
    out.update(thermal=project(f['heat']+correction(f['initial_no_clock'])))
    if mode=='all':
        old=it.gate(law,law['H'])[0]
        P=obs.teacher(d,m,y)
        A=it.gate(P,P['M'])[0]
        out.update(minimum=project(H),frozen=mom.correct(t,e['reduced'],old,4),
            flow=mom.correct(t,raw,old,4),band=project(e['reduced']),
            local4=mom.correct(t,f['fc'],A,4),known=mom.correct(t,H,A,4),
            approx=T,oldmin=mom.correct(t,H,old,4),
            partial=mom.correct(t,.75*e['reduced']+.25*H,old,4))
    # Complete-path integration also needs the unobserved terminal innovations.
    raw_y,q=ph.labels(d,m,t,fast=True)
    if abs(raw_y-y).max()>1.e-9:raise ArithmeticError('mismatched full path')
    out.update(hard=mom.poly(t/AMP),rb=mom.raw_integral(t,q['path'],q['energy']))
    final={'label_'+k:v for k,v in out.items()}
    if validate:
        import duo_precision as dp
        err=abs(T-it.gate(shifted,shifted['H'],scale=1.5,limit=0.)[1]).max(1)
        refine=it.gate(shifted,shifted['H'],scale=1.5,limit=0.)[0]
        ref=mom.correct(t,raw,refine,4)
        ref2=mom.correct(t,fast,refine,4)
        final['precision']=np.column_stack([err,abs(ref-out['full']).max(1),
                    abs(ref2-out['light']).max(1),dp.order(shifted['s'],shifted['H'])])
    return y,final
def build(n,m,s,mode,validate=False):
    from period_core import draws
    import duo_obs as obs
    from duo_challenger_bridge import all_forms
    cols=[];raw=[];xx=[]
    for j in range(0,n,256):
        size=min(n-j,256)
        p=s+j//256
        d=draws(size,K,m,p)
        t=np.random.default_rng(p+1000).uniform(-AMP,AMP,(size,2))
        kind=('all'if j<N else 'fast'if j<4096 else 'rb')if mode=='train'else mode
        y,labels=charges(d,m,t,kind,validate and kind=='all'and j==0)
        a=obs.features(y,m)
        b=all_forms(y,m,raw=a)['full']
        f=dict(a,**b)
        values=band.identify(y,f,m)
        raw.append({k:v for k,v in a.items()if k in ('s','h','p')})
        xx.append(dict(f,band_s=values['band_s'],band_h=values['band_h']))
        cols.append(dict(theta=t,**labels))
    out=dict(**dev.arrays(cols),m=m,tau=TAU,y=dev.arrays(xx),raw=dev.arrays(raw),seed=s)
    return out
def variant(d,field='band'):
    if field=='band':return dict(d,y=band.adjust(d['y']))
    if field=='bridge':return d
    if field=='old':return dict(d,y=dict(d['y'],**d['raw']))
    raise KeyError(field)
def check():
    rows=[]
    for m in (1,2,3):
        tr=dev.read(m,0)
        z=build(512,m,dev.seed(m,0),'train',True)
        ref=load(ROOT/'twogain_cache'/f'flow_{m}_0.npz')
        tests={'full':'all_both','frozen':'all_old','minimum':'all_start','band':'all_band','flow':'all_flow',
               'light':'light_joint','thermal':'light_heat','approx':'updated'}
        err={k:abs(z['label_'+k]-ref[w][:512]).max()for k,w in tests.items()}
        for k in ('hard','rb','local4','known'):err[k]=abs(z['label_'+k]-tr['label_'+k][:512]).max()
        for k in tr['y']:err['y_'+k]=abs(z['y'][k]-tr['y'][k][:512]).max()
        for k in ('light','full','hard','rb','test'):
            t=build(512,m,dev.seed(m,0),k)
            e=[abs(v-z[w]).max()for w,v in t.items()if w.startswith('label_')]
            e+= [abs(t['y'][w]-z['y'][w]).max()for w in t['y']]
            err['mode'+k]=max(e)
        err['precision']=z['precision'][:,:3].max()
        print(m,max(err.values()),flush=True)
        rows.append(dict(m=m,**err))
        assert max(err.values())<1.e-6
    save('twogain_data_check',rows)
def run(worker=0,total=1):
    for i,(m,u)in enumerate(CASES):
        path=sample_path(m,u)
        if i%total!=worker or path.exists():continue
        t=time.perf_counter()
        tr=build(LARGE,m,seed(m,u),'train',True)
        te=build(TEST,m,seed(m,u)+12000,'test')
        full={p+k:v for p,w in [('tr_',tr),('te_',te)]for k,v in w.items()}
        for key,v in full.items():
            for a in (v.values()if isinstance(v,dict)else(v,)):
                if not np.isfinite(a).all():raise ArithmeticError(key)
        assert tr['precision'][:,:3].max()<1.e-6
        dump(path,full)
        print(i,m,u,round(time.perf_counter()-t,3),tr['precision'][:,:3].max(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='generate':run(*map(int,sys.argv[2:]))
    else:raise ValueError
