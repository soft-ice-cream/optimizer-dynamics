"""Calibration for the two-gain likelihood with a phase bridge and nonlinear noise moments."""
from twogain_data import *
import duo_net as dn
import duo_shared as ds
import duo_challenger_newton as nt
import duo_challenger_base as db
import duo_challenger_linear as lin
def variants(test,k,limit):
    if k=='raw':
        x=dict(test['y'],**test['raw'])
    else:x=test['y']
    return ds.prepare(x,limit)
def features(x,m,update):
    if not update:return x
    # Let each mode see calibrated odds of shared vs independent clock.
    p=x['p'][:,None]
    s=x['s']
    h=x['h']
    O=x['odd'].copy();E=x['even'].copy()
    # Replace angular terms by their difference from the radial component.
    sr=O[:,:2];hr=E[:,:2]
    O[:,2:4]=s[:,0]-sr
    O[:,21:23]=s[:,1]-sr
    O[:,23:25]=p*s[:,1]+(1.-p)*s[:,0]
    E[:,2:4]=np.maximum(0.,np.diagonal(h[:,0],axis1=1,axis2=2)-hr)
    E[:,36:38]=np.maximum(0.,np.diagonal(h[:,1],axis1=1,axis2=2)-hr)
    E[:,38]=h[:,1,0,1]
    E[:,8]=x['p']
    return dict(x,odd=O,even=E)
def fit(train,s,key,n=N,limit=48.,base='new',update=True,width=16,steps=180,lr=.002,nodes=24,cap=3.):
    y=features(variants(train,base,limit),train['m'],update)
    cfg=ds.train(dict(train,y=y),key,s,n=n,steps=steps,width=width,lr=lr,limit=0.,nodes=nodes,cap=cap)
    cfg.update(field=base,update=int(update),restriction=limit)
    return cfg
def evaluate(x,t,mods,extra=False):
    # Evaluate with quadrature grades adjusted for both the sharper measurements and the neural shift.
    n=len(x['p'])
    z=dict()
    for k,c in mods.items():
        if c is None:v=np.zeros((n,5))
        elif 'detail'in c:v=lin.output(x,c)
        else:v=ds.output(features(x,int(c['m']),bool(c['update'])),c)
        z[k]=v
    tn=dn.poly(t/AMP)
    allout={k:np.empty((n,4))for k in mods}
    for order,ii in nt.blocks(x,1.7 if extra else 1.):
        nk=order+(18 if extra else 8)
        for j in range(0,len(ii),max(1,int(180000/nk**2))):
            sl=ii[j:j+max(1,int(180000/nk**2))]
            cache=dn.evaluation(db.pick(x,sl),t[sl],nodes=nk)
            for k,a in z.items():
                b=a[sl]
                q=cache['lp']+cache['logw']+b@cache['P'].T
                p=q.max(1)
                np.subtract(q,p[:,None],out=q);np.exp(q,out=q)
                val=q.sum(1)
                logZ=p+np.log(val)
                q/=val[:,None]
                log=cache['hard']+(b*tn[sl]).sum(1)-logZ
                prob=q[:,:nk*nk].sum(1)
                allout[k][sl]=np.column_stack([log,AMP*(q@cache['t']),prob])
    return allout
def dev(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    rows=[];audit=[]
    for j,(m,u)in enumerate(DEVS):
        if j%total!=worker or not path(m,u).exists():continue
        start=time.perf_counter()
        tr=read(m,u);te=read(m,u,False)
        used=2048
        for field,limit in (('new',48.),('raw',24.),('new',0.)):
            y=variants(te,field,limit)
            s=seed(m,u)+5000
            mods=dict(analytic=None)
            if limit==48.:
                specs=[(k,k,{})for k in ('local4','minimumH','reducedH','minimumM','reducedM','approx','part50','part75','rb','hard','known')]
                specs+= [('hard8','hard',dict(n=LARGE)),('rb8','rb',dict(n=LARGE,steps=300)),
                       ('local4plain','local4',dict(update=False)),('reduceplain','reducedH',dict(update=False)),
                       ('small','reducedH',dict(steps=96)),('large','reducedH',dict(width=32,steps=240)),
                       ('soft','reducedH',dict(steps=120,lr=.0015,cap=1.5))]
            elif limit==24.:
                specs=[('initial','reducedH',dict(update=False,nodes=18)),
                       ('local4','local4',dict(update=False,nodes=18))]
            else:specs=[]
            for name,k,options in specs:
                mods[name]=fit(tr,s,k,limit=limit,base=field,**options)
            if limit!=24.:
                v=variants(tr,field,limit)
                configs=nt.solve_case(dict(tr,y=v),2048,[('C4','local4',.015),('IC','reducedH',.015),('smallIC','reducedH',.05)])
                mods.update(configs)
            t=te['theta'][:used]
            v=db.pick(y,slice(used))
            o=evaluate(v,t,mods)
            if m==3:
                top=np.argsort(v['h'].max((1,2,3)))[-32:]
                val=evaluate(db.pick(v,top),t[top],mods,True)
                for name,z in val.items():
                    err=abs(z-o[name][top])
                    assert err.max()<1.e-6
                    audit.append(dict(m=m,u=u,field=field,limit=limit,key=name,err=err.max()))
            for name,z in o.items():
                cfg=mods[name]
                G=dn.metrics(z,t)
                d=dict(m=m,u=u,field=field,limit=limit,key=name,
                    second=float((tr['label_'+cfg['key']][:int(cfg['n'])]**2).sum(1).mean())if cfg is not None else 0.)
                rows.append(dict(**d,**G))
        print(m,u,round(time.perf_counter()-start,2),flush=True)
        save(f'twogain_dev_{worker}',rows)
        if audit:save(f'twogain_num_{worker}',audit)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
