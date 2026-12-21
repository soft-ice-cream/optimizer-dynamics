"""Confirm the action response on original and shifted domains. Disjoint training, development and test."""
from common import *
from exchange_test import perms,count,contrast,holm
import action_score as sc,gls,dependence as dep,exchange as ex
from transfer_physics import draw,confound
PLAN=[('weak',.015,256,1536),('std',.06,64,2048),('stress',.06,64,2048),
      ('pendulum',.06,32,2048),('quartic',.06,64,2048),('weak_quartic',.015,256,512)]
PRIMARY=('slope','gls','flow','cross','selected_nce')
def build(eps):
    s=70000000+int(eps==.06)*2000000
    start=time.perf_counter()
    x,y=sc.data(65536,s,eps)
    model=sc.fit(x,y,s+10000)
    msec=time.perf_counter()-start
    sc.save_model('response_'+str(int(eps*1000)),model)
    print('single channel',eps,round(msec,2),flush=True)
    t=time.perf_counter()
    x,y=ex.training(32768,s+20000,eps)
    suite=dep.train_suite(x,y,s+30000)
    selected=[dep.fit(x,s+30000+100*r,rank=1 if eps==.015 else 8) for r in range(3)]
    print('paired models',eps,round(time.perf_counter()-t,2),flush=True)
    return model,suite,selected
def evaluate(X,fitted,eps,m):
    model,suite,selected=fitted
    a=ex.basic(X)
    out={k:a[k] for k in ('slope','wnoise','endpoint')}
    out.update(dep.transform(X,suite))
    out['selected_nce']=np.concatenate([dep.predict(X,t) for t in selected],axis=1)
    z=[sc.predict(x,model) for x in X.transpose(2,0,1)]
    b=sc.pair(*z,m,1)
    for k in ('whole','cross','odd','var'):
        out['score' if k=='whole' else 'score_'+k]=b[k]
    out['exchanged_ratio']=sc.pair(*z,5-m,1)['whole']
    out['gls']=gls.apply(X,eps,m,1)['whole']
    assert all(np.isfinite(v).all() for v in out.values())
    return out
def pvalues(out,n,seed):
    q=[v[:,None,:] if v.ndim==2 else v for v in out.values()]
    starts=np.cumsum([0]+[x.shape[1] for x in q[:-1]])
    V=np.concatenate(q,axis=1)
    assert len(V)%n==0
    rows=[]
    for i in range(len(V)//n):
        u=V[i*n:(i+1)*n]
        a,b=(u-u.mean(0)).transpose(2,0,1)
        b=np.ascontiguousarray(b)
        idx=perms(n,np.random.default_rng(seed+i))
        # One column per separable term. All methods see the same randomization.
        norm=np.einsum('ip,kip->kp',a,b[idx])
        sums=np.add.reduceat(norm,starts,axis=1)
        rows.append(count(sums))
    return dict(zip(out,np.array(rows).T))
def batch(env,eps,L,seed,on):
    if env in ('std','stress','weak'):
        return ex.measured(L,seed,env=='stress',bool(on),eps)
    tag='pendulum' if env=='pendulum' else 'quartic'
    return np.concatenate([draw(1024,seed+100*j,tag,eps,64,couple=bool(on)) for j in range(L//1024)])
def collect(stat,changes,bank,p,env,n,on):
    st,ds=contrast({'flow':p['score'],**{k:v for k,v in p.items() if k not in ('score','flow')},
                     'supervised_flow':p['flow']},env,on,n)
    def rename(k):return {'flow':'score','supervised_flow':'flow'}.get(k,k)
    for q in st:q['method']=rename(q['method'])
    for q in ds:
        q['other']=rename(q['other'])
        q['primary']=int(on and env in ('weak','std','stress') and q['other'] in PRIMARY)
        if q['primary'] and q['other'] in ('selected_nce','slope','gls'):
            print('delta',q['other'],round(q['delta'],4),round(q['exact'],6),flush=True)
    stat.extend(st);changes.extend(ds)
    for k,t in p.items():bank[env+'__'+str(on)+'__'+k]=t
    print(env,on,len(p['score']),{k:round(float(p[k].__le__(.05).mean()),3)
          for k in ('score','score_cross','slope','gls','flow','cross','selected_nce','exchanged_ratio')},flush=True)
def selfcheck():
    g=np.random.default_rng(69100000)
    out={str(i):g.normal(size=(192,i,2)) for i in range(1,7)}
    out['scalar']=g.normal(size=(192,2))
    q=pvalues(out,64,69100100)
    for i in range(3):
        idx=perms(64,np.random.default_rng(69100100+i))
        for k,v in out.items():
            a,b=v[i*64:(i+1)*64].reshape(64,-1,2).transpose(2,0,1)
            val=count(np.array([np.trace(np.cov(np.column_stack([a,b[o]]).T)[:a.shape[1],a.shape[1]:]) for o in idx]))
            assert val==q[k][i],(val,q[k][i])
    print('permutation audit passed')
def run():
    selfcheck()
    stats=[];deltas=[];bank={};fitted={}
    for j,(env,eps,n,ng) in enumerate(PLAN):
        if eps not in fitted:fitted[eps]=build(eps)
        m=3 if 'quartic' in env else 2
        start=time.perf_counter()
        for on in (0,1):
            seed=80000000+2000000*j+1000000*on
            L=8192;total=n*ng
            assert total%L==0
            modes=['none','common_level','common','opposed'] if (env=='std' and not on) else ['none']
            cells={k:[] for k in modes}
            for i in range(total//L):
                X=batch(env,eps,L,seed+i*1600,on)
                for k in modes:
                    Z=confound(X,seed+300000+i,k)
                    out=evaluate(Z,fitted[eps],eps,m)
                    cells[k].append(pvalues(out,n,seed+500000+i*(L//n)))
                if (i+1)%16==0:print(env,on,i+1,'/',total//L,round(time.perf_counter()-start,2),flush=True)
            for k,parts in cells.items():
                p={a:np.concatenate([v[a] for v in parts]) for a in parts[0]}
                collect(stats,deltas,bank,p,env if k=='none' else k,n,on)
            np.savez_compressed(ROOT/'response_p.npz',**bank)
            save('response_test',stats)
    holm(deltas)
    assert sum(d['primary'] for d in deltas)==15
    save('response_differences',deltas)
if __name__=='__main__':run()
