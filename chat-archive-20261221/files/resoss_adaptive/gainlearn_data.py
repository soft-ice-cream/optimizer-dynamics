"""Shared data generation. Only observation-derived features are stored for inference."""
from common import *
from period_store import dump,load
from period_core import draws,TAU
from posterior_gate import AMP
from gainlocal import equation
from gainlocal_integral import posterior
from gainlearn_features import features
from duo_moments import poly,raw_integral
from gainlocal_dev import CAND
K=12
def path(m,u):return ROOT/'gainlearn_cache'/f'dev_{m}_{u}.npz'
def teacher(y,m,mode='dense'):
    return posterior(equation(y,m,**CAND[mode]))[:,4:9]
def chunk(n,m,s,plan,study=False):
    from gain_detune import raw
    from gain_deltacv import loglaw,fit,correction
    from duo_physics import labels
    import twogain_plan as legacy
    d=draws(n,K,m,s)
    t=np.random.default_rng(s+1000).uniform(-AMP,AMP,(n,2))
    q=poly(t/AMP)
    a={'t':t}
    if plan in ('train','full','compact'):
        y,g=raw(d,m,t)
        if plan!='compact':
            B,M=fit(loglaw(g))
            a['full']=g['light']+correction(g,B)
        if plan=='train':
            a.update(light=g['light'],frozen=g['exp'],est=M,
                   heat=g['light']+correction(g,B,'heat'),joint=g['light']+correction(g,B,'joint'),
                   naive=g['light']+correction(g,B,feedback=0.))
        if plan!='full':
            V,T=fit(loglaw(g,6,8),degree=2)
            a['compact']=g['light']+correction(g,V)
    elif plan=='light':
        y,v=legacy.charges(d,m,t,'light')
        a['light']=v['label_light']
    if plan in ('train','test','rb','hard','teacher','medium'):
        z,r=labels(d,m,t,fast=True)
        if plan=='train':
            assert abs(y-z).max()<1.e-9
        else:y=z
        if plan in ('train','rb'):
            a['rb']=raw_integral(t,r['path'],r['energy'])
        if plan in ('train','hard'):a['hard']=q
        if plan in ('train','teacher'):
            a['teacher']=teacher(y,m)
        if plan=='medium':a['medium']=teacher(y,m,'medium')
        if plan=='test':
            for name in ('dense','medium'):
                a['ref_'+name]=posterior(equation(y,m,**CAND[name]),t)[:,:4]
    x=features(y,m)
    if plan=='test':a['ref_prior']=posterior(x['z'],t)[:,:4]
    if study:a['obs']=y
    return dict(**a,**x)
def build(n,m,s,plan='train',study=False):
    rows=[chunk(min(n-j,256),m,s+j//256,plan,study)for j in range(0,n,256)]
    z={k:np.concatenate([r[k]for r in rows])for k in rows[0]}
    if not all(np.isfinite(v).all()for v in z.values()):raise ArithmeticError
    return z
def dev(m):
    for u in range(4):
        if path(m,u).exists():continue
        s=3401000000+m*1000000+u*30000
        before=time.perf_counter()
        a=build(8192,m,s,study=True)
        print(m,u,'train',time.perf_counter()-before,flush=True)
        b=build(8192,m,s+10000,'test',True)
        dump(path(m,u),dict(m=m,u=u,seed=s,train=a,test=b))
        print(m,u,'both',time.perf_counter()-before,flush=True)
def check():
    rr=[]
    for m in (1,2,3):
        s=3400700000+20000*m
        a=chunk(256,m,s,'train')
        for plan in ('hard','rb','teacher','light','compact','full','test'):
            b=chunk(256,m,s,plan)
            e=max(abs(b[k]-a[k]).max() for k in b if not k.startswith('ref'))
            if plan=='test':
                v=b['ref_dense']
                e=max(e,abs(v[:,1:3]/AMP-a['teacher'][:,:2]).max())
            print(m,plan,e,flush=True)
            assert e<1.e-7
            rr.append(dict(m=m,plan=plan,maxdiff=e))
    save('gainlearn_data_check',rr)
if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:dev(int(sys.argv[1]))
