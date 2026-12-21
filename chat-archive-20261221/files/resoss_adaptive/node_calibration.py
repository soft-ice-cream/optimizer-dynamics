"""Score and information scaling solely from independent uncoupled oscillators."""
from node_graph import *
from scipy.stats import rankdata

def cross(a,b):
    return a.T@b
def even_dot(a,b):
    """Average s_ij(a) s_ij(b) over ordered distinct nodes, in linear memory."""
    m,u=a;v,t=b
    n=len(m)
    diag=np.sum(m*u,axis=1)*np.sum(v*t,axis=1)
    sum1=np.sum(cross(m,v)*cross(u,t))
    sum2=np.sum(cross(m,t)*cross(u,v))
    return 2.*(sum1+sum2-2.*np.sum(diag))/(n*(n-1))
def qmean(x,H):
    n=len(x)
    per=np.einsum('bi,bij,bj->b',x,H,x)
    return 2.*(np.sum(H.sum(0)*cross(x,x))-per.sum())/(n*(n-1))
def moments(estimate_mu,H,truth,allow=True):
    x=tuple(column(v) for v in estimate_mu)
    y=truth
    vv=even_dot(x,x)
    vs=even_dot(x,y)
    q=qmean(x[0],H)
    if allow and min(vv,vs,q)<=0.:raise ArithmeticError('Nonpositive score calibration.')
    a=vs/vv
    b=vs*a/q
    return dict(var=vv,inner=vs,q=q,scale=a,info=b,ratio=vs/q)
def score_inputs(y,eps,model=None):
    f=blocks(y,eps)
    H=precision(y,eps)
    mu=(f['z'],f['u']) if model is None else infer(f,model)
    return mu,H
def estimate_cal(d,eps=.06,model=None,rb=True):
    raw=(d['sm'],d['su']) if rb else (d['m'],d['u'])
    mu,H=score_inputs(d['y'],eps,model)
    return moments(mu,H,raw)
def verify():
    m=37;d=singletons(m,1153000000,smoothed=True)
    p,H=score_inputs(d['y'],.06)
    x=tuple(column(x)for x in p);y=(d['sm'],d['su'])
    ind=edge_indices(m)
    a=(x[0]@x[1].T);b=y[0]@y[1].T
    q=x[0]@H@x[0].T
    z=np.diagonal(q,axis1=1,axis2=2)
    err=dict(vs=abs(even_dot(x,y)-np.mean((a+a.T)[ind]*(b+b.T)[ind])),
             qq=abs(qmean(x[0],H)-np.mean((z+z.T)[ind])))
    assert max(err.values())<1.e-10
    print(err,flush=True);record('node_calibration_check',err)
def readfile(name):
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)
def au(y,t):
    r=rankdata(t.ravel());m=y.sum()
    return (r[y.ravel()>0].sum()-m*(m+1)*.5)/(m*(len(r)-m))
def report(label,y,z):
    avg=np.mean((z>0)==y)
    return dict(key=label,auc=au(y,z),acc=avg,bce=np.mean(np.logaddexp(0.,-(2*y-1)*z)))
def explore():
    rows=[];stats=[]
    d=singletons(4096,1153100000,smoothed=True)
    for bit,label in enumerate(['analog','bit']):
        t=dict(d)
        if bit:t['y']=np.sign(d['y'])
        candidates=[('analytic',None),('learned',readfile('node_bit_mse' if bit else 'node_dev_full_1_mse_1')),
                    ('slow',readfile('node_bit_slow' if bit else 'node_dev_slow_1_mse_1'))]
        x=blocks(t['y'])
        h=precision(t['y'],.06)
        for j,(name,model) in enumerate(candidates):
            p=(x['z'],x['u']) if model is None else infer(x,model)
            q=moments(p,h,(d['sm'],d['su']))
            stats.append(dict(sensor=label,key=name,**q))
            print(label,name,{k:round(float(v),4) for k,v in q.items()},flush=True)
        save('node_calibration_dev',stats)
    for cid,(n,lam) in enumerate([(5,1.),(10,1.),(10,.5),(5,.5)]):
        raw,e=simulate(1536,n,1153200000+10000*cid,.06,lam)
        for bit,label in enumerate(['analog','bit']):
            y=raw.reshape(-1,T,P);y=np.sign(y) if bit else y
            h=precision(y,.06)
            x=blocks(y)
            for name,model in [('analytic',None),('learned',readfile('node_bit_mse' if bit else 'node_dev_full_1_mse_1')),
                    ('slow',readfile('node_bit_slow' if bit else 'node_dev_slow_1_mse_1'))]:
                p=(x['z'],x['u']) if model is None else infer(x,model)
                q=next(z for z in stats if z['sensor']==label and z['key']==name)
                S,H=build(x,n,h,p)
                for key,s in [('linear',lam*S),('rawbp',edge_posterior(S,H,lam)),
                              ('correct',edge_posterior(S*q['scale'],H*q['info'],lam))]:
                    v=report(key,e,s)
                    rows.append(dict(n=n,lam=lam,sensor=label,model=name,**v))
            print(n,lam,label,[('%.4f'%r['auc'],'%.4f'%r['bce']) for r in rows[-9:]],flush=True)
            save('node_calibrated_dev',rows)
if __name__=='__main__':verify();explore()
