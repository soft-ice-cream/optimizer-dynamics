"""Common-base posterior scoring with two distinct unbiased estimators and hard truth."""
from origin_fit import *
from scipy.special import softmax,logsumexp
from scipy.stats import kstest
COL=('joint','hard','origin','mse_joint','mse_hard','mse_origin','coverage90','KS','posterior_abs','mae')
TEST=('joint','hard','origin','mse_joint','mse_hard','mse_origin')
def point(meas,b,cfg):
    theta=meas['theta']
    a=net.output(meas['y'],cfg)if cfg is not None else np.zeros((len(theta),2))
    lp=a@b['P']+b['lp']+b['lw']
    ls=logsumexp(lp,axis=1)
    probs=np.exp(lp-ls[:,None])
    avg=AMP*(probs@b['z'])
    # F(x) integrates below the true observation, also with a change of interval.
    t=b['t']
    span=(1.+t)*.5
    nodes=-1.+span[:,None]*(1.+b['z'])
    c=net.pn.analytic_coeff(meas['y'])
    prior=net.rn.base(c,nodes)
    pol=a[:,0,None]*nodes+a[:,1,None]*.5*(3.*nodes*nodes-1.)
    F=span*np.exp(logsumexp(prior+pol+b['lw'],axis=1)-ls)
    hard=b['h']-ls+np.einsum('ni,ni->n',b['sample'],a)
    return a,hard,F,avg
def evaluate(c):
    cc=load(models(*c))
    assert list(cc['keys'])==NAMES and cc['seed']==seed(*c)+5000
    x=read_data(c,False);train=read_data(c,True)
    theta=x['theta']
    b=net.setup(x,48)
    y={k:v[:128] if isinstance(v,np.ndarray) and v.ndim else v for k,v in x.items()}
    y['y']={k:v[:128]for k,v in x['y'].items()}
    bt=net.setup(y,96)
    _,h0,F0,mu0=point(x,b,None)
    pooled=[];cost=[];check=[];peek=[]
    for key in NAMES:
        cfg=cc.get(key)
        assert (key=='analytic')==(cfg is None)
        a,h,F,mu=point(x,b,cfg)
        _,hh,FF,mm=point(y,bt,cfg)
        check.append([max(abs(h[:128]-hh)),max(abs(F[:128]-FF)),max(abs(mu[:128]-mm)),max(F),min(F)])
        p=b['sample']
        j=x['label_joint']-p;r=x['label_origin']-p
        E=(mu-theta)**2
        de=-2.*(mu-mu0)*AMP
        data=np.column_stack([h+(a*j).sum(1),h,h+(a*r).sum(1),E+de*j[:,0],E,E+de*r[:,0],
             (F>=.05)&(F<=.95),F,abs(mu),abs(mu-theta)])
        peek.append(data[:40])
        pooled.append(data)
        v=cfg or {}
        k='label_'+str(v.get('key',''))
        moment=train[k][:int(v['n'])] if cfg else np.zeros((1,2))
        cost.append([float(v.get('export',0)),float(v.get('seconds',0)),int(v.get('unique',0)),
                    float((moment[:,0]**2).mean()),float((moment[:,1]**2).mean())])
    z=np.stack(pooled)
    cov=np.array([np.cov(v) for v in z[:,:,:6].transpose(2,0,1)])
    stats=z.mean(1)
    stats[:,7]=np.array([kstest(v,'uniform',method='asymp').statistic for v in z[:,:,7]])
    assert np.all(np.isfinite(z)) and np.isfinite(cov).all()
    # Store sufficient group statistics for testing score/target identities on unseen weak probes.
    v=x['check_aux']
    probe=np.column_stack([np.ones_like(theta),theta,theta**2,np.tanh(v[:,0]),v[:,2]-.5,v[:,3]-.09,v[:,4]-.09,
        np.tanh(v[:,1]),v[:,5]-1.,v[:,6],np.tanh(x['y']['odd'][:,0]),np.tanh(x['y']['even'][:,7]),
        np.tanh(x['y']['analytic'][:,0]),np.sin(v[:,6]+v[:,0]),np.cos(v[:,0])])
    delta=x['score_origin']-x['score_joint']
    displacement=x['label_origin']-x['label_joint']
    conv=np.column_stack([delta*probe[:,k]for k in range(probe.shape[1])]+
                         [displacement[:,j]*probe[:,k]for j in range(2)for k in (0,*range(3,probe.shape[1]))])
    tags=sorted(k[6:]for k in train if k.startswith('score_'))
    sec=np.array([(train['score_'+k]**2).mean()for k in tags])
    dump(scores(*c),dict(seed=seed(*c),names=np.array(NAMES),metrics=np.array(COL),stat=stats,
         cov=cov,peek=np.stack(peek),cost=np.array(cost),numerics=np.array(check),probe=conv.mean(0),
         probe2=(conv**2).mean(0),tags=np.array(tags),second=sec))
def run(worker=0,total=1):
    assert 0<=worker<total
    for j,c in enumerate(CASES):
        if j%total!=worker or scores(*c).exists() or not models(*c).exists():continue
        t=time.perf_counter()
        evaluate(c)
        print(j,c,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
