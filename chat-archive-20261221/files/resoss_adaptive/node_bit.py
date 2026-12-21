"""A single-bit sensor only returns the sign of each noisy displacement."""
from node_fit import *
import node_graph as ng

def data(m,s,bit=True,eps=.06):
    d=singletons(m,s,eps,smoothed=True)
    if bit:d['y']=np.where(d['y']>=0.,1.,-1.)
    return d,blocks(d['y'],eps)
def read_model(f):
    with np.load(f,allow_pickle=False) as z:return dict(z)
def check():
    g=np.random.default_rng(1150000000)
    y=np.where(g.normal(size=(1024,T,P))>0.,1.,-1.)
    y[:3]=1.;y[3]=-1.
    x=blocks(y);r=blocks(-y)
    d=dict(error=0.)
    for k in ['info','base','extra','v','z','u']:
        sign=-1. if k in ('v','z','u') else 1.
        d[k]=abs(x[k]-sign*r[k]).max()
    d['error']=max(d.values())
    assert d['error']<1.e-9
    record('node_bit_check',d);print(d,flush=True)
def study():
    torch.set_num_threads(1)
    s=1150100000
    d,x=data(6144,s)
    models={}
    for key,cond,loss,skip,kind in [
              ('mse',True,'mse',True,'full'), ('slow',True,'mse',True,'slow'),
              ('noskip',True,'mse',False,'full'), ('raw',True,'mse',False,'raw'),
              ('unsmoothed',False,'mse',True,'full'),('mixed',True,'mixed',True,'full'),
              ('pair',True,'pair',True,'full')]:
        model=fit(d,x,s+1000,kind=kind,cond=cond,loss=loss,skip=skip,steps=800)
        np.savez_compressed(ROOT/f'node_bit_{key}.npz',**model)
        models[key]=model
        print('fitted',key,flush=True)
    W=linear_fit(d['y'],d,True,.04)
    np.savez_compressed(ROOT/'node_bit_linear.npz',coef=W)
    rows=[]
    fb=read_model(ROOT/'node_dev_full_1_mse_1.npz')
    for j,(n,lam,eps) in enumerate([(5,1.,.06),(10,1.,.06),(5,.5,.06),(10,.5,.06),(5,.5,.015)]):
        k=1024
        y,a=simulate(k,n,1150200000+j*1000,eps,lam)
        yr=y.reshape(-1,T,P)
        y=np.sign(yr)
        x=blocks(y,eps)
        f=blocks(yr,eps)
        est={'instant': compute((x['z'],x['u']),n),'linear':linear_score(y,W,n),
             'analog':compute(infer(f,fb),n),'unaltered':compute(infer(x,fb),n)}
        for key,model in models.items():est[key]=compute(infer(x,model),n)
        H=ng.precision(y,eps)
        for name,mu in [('instant',None),('mse',infer(x,models['mse']))]:
            u,Q=ng.build(x,n,H,mu)
            for factor in [0.,.1,.25,.5,1.]:
                score=ng.edge_posterior(u,Q*factor,lam)/lam
                est[name+'_bp'+str(factor)]=score
        for name,val in est.items():
            rows.append(dict(case=j,n=n,lam=lam,eps=eps,key=name,**metrics(a,val,lam)))
        print(j,[(k,round(auc(a,v),4))for k,v in est.items() if not k.startswith('instant_')],flush=True)
        save('node_bit_dev',rows)
if __name__=='__main__':check();study()
