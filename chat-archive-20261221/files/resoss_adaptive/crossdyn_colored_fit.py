"""Matched colored-clock tests. Conda CPU torch only. Run after crossdyn_colored.py."""
from crossdyn_colored import *
from crossdyn_net import fit,predict
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
from posterior_net import quadrature_density
METHOD='scale:joint/weak'
NETS=[METHOD,'scale','scale:dynamic/weak','scale:reduced/weak']
ALL=NETS+['analytic']
def one(env,u):
    d=load(file(env,u))
    s=seed(env,u)
    assert int(d['seed'])==s and str(d['env'])==env
    tr,te=d['train'],d['test']
    tr['amp']=AMP
    trial={'seed':s,'env':env,'u':u,'names':np.array(ALL)}
    gain=[];stats=[]
    for key in ALL:
        if key=='analytic':
            c=te['features'][:,:2]*np.array([AMP,-AMP**2/3.])
        else:
            cfg=fit(tr,key,s+5000,steps=120)
            c=predict(te['features'],cfg)
            trial['net'+str(ALL.index(key))]=cfg
        g,p=quadrature_density('exp2',c,te['z'],AMP,64)
        a,b=quadrature_density('exp2',c[:128],te['z'][:128],AMP,128)
        err=max(np.max(abs(g[:128]-a)),np.max(abs(p[:128]-b)))
        if not np.isfinite(g).all() or not np.isfinite(p).all() or err>1.e-7:
            raise ArithmeticError('Invalid probabilities')
        stats.append([g.mean(),np.mean(abs(p-.5)<=.45),p.mean(),p.var(),err])
        gain.append(g)
    power=np.array([np.mean((tr[k]/tr['jac'])**2)for k in ('path','force','dynamic','reduced','joint')])
    expected=tr['predicted'].mean()
    trial.update(stats=np.array(stats),cov=np.cov(np.array(gain)),power=power,expected=expected)
    dump(file(env,u,SAVED),trial)
def run():
    import torch
    torch.set_num_threads(1)
    for env,u in cases():
        if file(env,u,SAVED).exists():continue
        one(env,u)
        print(env,u,flush=True)
def report():
    raw=[];summary=[];comparisons=[];energy=[]
    for env,u in cases():
        d=load(file(env,u,SAVED))
        assert int(d['seed'])==seed(env,u) and list(d['names'])==ALL
        for i,key in enumerate(ALL):
            a,b,c,e,f=d['stats'][i]
            raw.append(dict(env=env,u=u,key=key,gain=a,coverage90=b,pit_mean=c,pit_var=e,error=f))
        path,force,dyn,red,joint=d['power']
        pred=float(d['expected'])
        energy.append(dict(env=env,u=u,path=path,force=force,dynamic=dyn,reduced=red,joint=joint,
                           predicted=pred,observed=dyn-red,gap=dyn-red-pred,additional=red-joint))
    for env in ENV:
        for field in ('gain','coverage90'):
            def get(key):return np.array([v[field] for v in raw if v['key']==key and v['env']==env])
            base=get(METHOD)
            for key in ALL:
                obs=get(key)
                val,lo,hi=ci(obs)
                summary.append(dict(env=env,metric=field,key=key,mean=val,low=lo,high=hi))
                if key==METHOD or field!='gain':continue
                x=base-obs
                m,l,h=ci(x)
                win=int((x>0.).sum());loss=int((x<0.).sum())
                p=float(ttest_1samp(x,0.).pvalue) if x.std()>1.e-14 else 1.
                sign=float(binomtest(win,win+loss).pvalue) if win+loss else 1.
                comparisons.append(dict(env=env,key=METHOD,ref=key,mean=m,low=l,high=h,wins=win,
                                        losses=loss,p=p,sign=sign,primary=1,holm=''))
        for key in list(energy[0])[2:]:
            x=[v[key] for v in energy if v['env']==env]
            m,l,h=ci(x)
            summary.append(dict(env=env,metric='label',key=key,mean=m,low=l,high=h))
    assert adjust(comparisons)==8
    for name,rows in [('stats',raw),('means',summary),('comparison',comparisons),('power',energy)]:
        save('crossdyn_colored_'+name,rows)
    for row in comparisons:print(row['env'],row['ref'],float(row['mean']),float(row['holm']))
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
