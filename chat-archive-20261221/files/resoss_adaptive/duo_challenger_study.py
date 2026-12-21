"""Frozen comparison of calibrated conditional energies and independent bounded flows."""
from common import *
from duo_plan import *
import duo_challenger_flow as flow
import duo_challenger_metric as met
import duo_challenger_newton as newton
import duo_challenger_base as base
import duo_challenger_linear as lin
import duo_net as joint
from scipy.stats import kstest
PRIMARY='C4'
CALIB={
    2048:[('C4','local4',.015),('C2','local2',.015),('C3','local',.015),('Heat','heat',.015),
          ('Path','path',.015),('Teacher','teacher',.015),('RB2','rb',.015),('H2','hard',.05),('H2_reg','hard',.015)],
    4096:[('RB4','rb',.015),('H4','hard',.05),('H4_reg','hard',.015)],
    8192:[('RB8','rb',.015),('H8','hard',.05),('H8_reg','hard',.015)]}
CLIPPED={2048:[('C4_clip','local4',.015)],8192:[('RB8_clip','rb',.015),('H8_clip','hard',.05)]}
FLOWS={'NSF':flow.specs(2)['raw3drop'],'RQ':flow.specs(2)['r1shuffle']}
BASE='analytic'
MAIN=[r[0]for items in CALIB.values()for r in items]
ALT=[r[0]for items in CLIPPED.values()for r in items]
NAMES=[*MAIN,*FLOWS,BASE,*ALT]
REF=[k for k in NAMES if k!=PRIMARY and not k.endswith(('_reg','_clip'))]
assert len(REF)==14
def model_file(m,u):
    return ROOT/'duo_challenger_models'/f'{m}_{u:02d}.npz'
def score_file(m,u):
    return ROOT/'duo_challenger_scores'/f'{m}_{u:02d}.npz'
def clip(y,limit=24.):
    v=np.max(np.abs(AMP*y['s']),axis=-1)
    h=np.linalg.eigvalsh(AMP**2*y['h'])[:,:,-1]
    alpha=limit/np.maximum(limit,np.maximum(v,h))
    return dict(y,s=y['s']*alpha[:,:,None],h=y['h']*alpha[:,:,None,None])
def trained(m,u,dev=False):
    import torch
    torch.set_num_threads(1)
    d=dev_high(m,u)if dev else read_data(m,u,True)
    s=seed(m,u,dev)+7000
    p=dict(m=m,u=u,seed=s,torch=str(torch.__version__),names=np.array(NAMES))
    for options,obs in [(CALIB,d),(CLIPPED,dict(d,y=clip(d['y'])))]:
        for n,keys in options.items():p.update(newton.solve_case(obs,n,keys))
    for name,v in FLOWS.items():
        tic=time.perf_counter()
        if v.get('residual',True):
            d0=flow.data(d)
        else:
            d0=dict(theta=d['theta'],y=d['y'])
        setup=time.perf_counter()-tic
        tic=time.perf_counter()
        cfg=flow.fit(d0,s,**v)
        p[name]=dict(**cfg,setup=setup,fit=time.perf_counter()-tic)
    if not dev:dump(model_file(m,u),p)
    return p
def score_flow(d,cfg):
    # Check normalization of each marginal integration and refine the narrowest cases.
    residual=int(cfg['residual'])
    c=flow.output(d['y'],cfg)
    gain,pit=flow.evaluate(d,cfg)
    def vals(sel,n):
        if residual:return met.residual(base.pick(d['y'],sel),c[sel],n)
        return met.direct(c[sel],int(cfg['k']),n)
    full=vals(slice(None),24 if residual else 16)
    counts=0
    for j in range(4):
        ix=np.flatnonzero(np.abs(full[:,3]-1.)>1.e-7)
        if not len(ix):break
        full[ix]=vals(ix,(48 if residual else 32)*2**j)
        counts+=len(ix)
    mass=max(abs(full[:,3]-1.))
    if mass>1.e-5:raise ArithmeticError('Marginal integration unreliable')
    return np.column_stack([gain,full[:,:3]]),pit,mass,counts
def predict_one(y,cfg,key):
    """Deployment with observed features only. Returns the two means and sign probability."""
    if key in FLOWS:
        c=flow.output(y,cfg)
        v=met.residual(y,c,48)if key=='RQ'else met.direct(c,int(cfg['k']),40)
        return v[:,:3]
    y=clip(y)if key in ALT else y
    obs=dict(y=y,theta=np.zeros((len(y['p']),2)))
    return met.linear_score(obs,{key:cfg})[key][:,1:]
def scored(m,u,dev=False,p=None):
    if p is None:p=load(model_file(m,u))
    assert int(p['seed'])==seed(m,u,dev)+7000 and list(p['names'])==NAMES
    d=read_data(m,u,False,dev)
    t=d['theta'];y=d['y'];n=len(t)
    assert set(d)=={'theta','y','seed','tau','m','amp'}
    c=base.prepare(y,t)
    test=flow.data(d,coord=c)
    sel=np.unique(np.r_[np.arange(96),np.argsort(abs(y['h']).max((1,2,3)))[-32:]])
    small=dict(theta=t[sel],y=base.pick(y,sel))
    vals={};ref={};cost={};misc={};pit={}
    for keys,fn in [([*MAIN,BASE],lambda x:x),(ALT,clip)]:
        cfgs={k:p.get(k)for k in keys}
        tick=time.perf_counter()
        z=met.linear_score(dict(d,y=fn(y)),cfgs)
        elapsed=(time.perf_counter()-tick)/len(keys)
        r=met.linear_score(dict(small,y=fn(small['y'])),cfgs,True)
        vals.update(z);ref.update(r);cost.update({k:elapsed for k in keys})
    baserr=np.max(abs(c['log']-vals[BASE][:,0]))
    if baserr>1.e-6:raise ArithmeticError(f'Base log normalization error {baserr:.3g}')
    s=base.prepare(small['y'],small['theta'],48)
    short=flow.data(small,coord=s)
    for key in FLOWS:
        cfg=p[key]
        tick=time.perf_counter()
        pred,r,mass,counts=score_flow(test,cfg)
        cost[key]=time.perf_counter()-tick
        pit[key]=r;vals[key]=pred
        high=met.flow_score(short,cfg,True)
        ref[key]=high[:,:4]
        misc[key]=dict(mass=mass,counts=counts,uniform1=kstest(r[:,0],'uniform').statistic,
             uniform2=kstest(r[:,1],'uniform').statistic,corr=np.corrcoef(r.T)[0,1])
    rows=[];stats=[];peek=[]
    for k in NAMES:
        v=vals[k]
        if np.any(~np.isfinite(v))or v[:,3].min()<-1.e-7 or v[:,3].max()>1.+1.e-7:
            raise ArithmeticError('Invalid posterior')
        diff=abs(v[sel]-ref[k]).max(axis=0)
        chk=misc.get(k,{})
        mr=joint.metrics(v,t)
        stats.append(list(mr.values()))
        rows.append([cost[k],*diff,*[chk.get(q,0.)for q in ('mass','counts','uniform1','uniform2','corr')]])
        peek.append(v[sel])
    perf=dict(m=m,u=u,seed=seed(m,u,dev),n=n,names=np.array(NAMES),metrics=np.array(list(mr)),stat=np.array(stats),
           num=np.array(rows),peek=np.stack(peek),ids=sel,theta=t[sel],base=baserr,
           cov=np.cov(np.stack([vals[k][:,0]for k in NAMES])))
    if not dev:dump(score_file(m,u),perf)
    return perf
def run(mode='both',worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    assert mode in ('dev','train','score','both')
    for j,(m,u)in enumerate(CASES):
        if j%total!=worker:continue
        t=time.perf_counter()
        if mode=='dev':
            if u:continue
            cfg=trained(m,u,True)
            a=scored(m,u,True,cfg)
            print(m,np.round(a['stat'][:,0],6),a['num'][:,1:6].max(0),round(time.perf_counter()-t,2),flush=True)
            continue
        if not path(m,u).exists():continue
        if mode in ('train','both')and not model_file(m,u).exists():trained(m,u)
        if mode in ('score','both')and model_file(m,u).exists()and not score_file(m,u).exists():scored(m,u)
        if time.perf_counter()-t>.2:print(m,u,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
