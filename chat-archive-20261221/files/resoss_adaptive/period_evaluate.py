"""Finite-parameter power on fresh physical paths. Each test group is saved."""
from period_model import *
GROUP_BLOCK=16
def grouped(models,m,start,count,size,theta,negative=False):
    assert (GROUP_BLOCK*size)%256==0 or size==POS
    if size==POS:blocks=32
    else:blocks=GROUP_BLOCK
    assert blocks*size%256==0
    vals=[]
    for i in range(0,count,blocks):
        n=min(blocks,count-i)*size
        params=theta if np.ndim(theta)==0 else theta[i*size:i*size+n]
        y=batch(n,K,m,start+i*size//256,theta=params)
        x=pr.features(y,m)
        out=scores(x,models).reshape(-1,size,len(ALL),2)
        v=out[:,:POS,:,0];e=out[:,:POS,:,1]
        a=THETA*v
        j=.5*THETA**2*e+a-np.logaddexp(a,-a)+np.log(2.)
        z=out[:,:,:,1]
        data=[v.sum(1),z.sum(1),j.sum(1),np.arcsinh(.5*THETA**2*z).sum(1)]
        vals.append(np.stack(data,axis=-1))
    return np.concatenate(vals)
def physical_scores(models,m,u):
    t=seed(m,u)
    size=MIX[m-1]
    rng=np.random.default_rng(t+9000)
    sign=(2*rng.integers(0,2,TEST*size)-1)*THETA
    neg=grouped(models,m,t+3000,CAL+TEST,size,0.,True)
    alt=grouped(models,m,t+5000,TEST,size,sign)
    pos=grouped(models,m,t+7000,TEST,POS,THETA)
    # Primary channels are [known sign, mixture]. Auxiliary channels use
    # a joint log-ratio proxy for +theta and a saturated mixture score.
    alt[:,:,::2]=pos[:,:,::2]
    return dict(cal=neg[:CAL],null=neg[CAL:],alt=alt,sign_count=(sign>0).sum())
def risk_scores(models,m,u):
    dat=load(riskfile(m,u))
    assert int(dat['seed'])==seed(m,u)
    v=scores(dat['y'],models)
    truth=dat['smooth']
    assert v.shape[0]==RISK and np.isfinite(truth).all()
    r=(v*v-2.*v*truth[:,None,:])/nn.scale(m)**2
    return dict(risk=r.mean(0),risk_moment=(r*r).mean(0),mean=v.mean(0),
        prediction=(v*v).mean(0),cross=np.mean(v*truth[:,None,:],axis=0),
        label_moment=np.mean(truth**2,axis=0))
def stat(m,u):
    models=load(modelfile(m,u))
    assert int(models['m'])==m and int(models['u'])==u
    now=time.perf_counter()
    values=physical_scores(models,m,u)
    dt=time.perf_counter()-now
    if riskfile(m,u).exists():values.update(risk_scores(models,m,u))
    values.update(m=m,u=u,seed=seed(m,u),names=np.array(ALL),time_physical=dt,
                   records=(2*TEST+CAL)*MIX[m-1]+TEST*POS)
    dump(scorefile(m,u),values)
def run(worker=0,total=1):
    assert 0<=worker<total
    missing=0
    for i,(m,u) in enumerate(CASES):
        if i%total!=worker:continue
        if not modelfile(m,u).exists():
            missing+=1
            continue
        t=time.perf_counter()
        path=scorefile(m,u)
        if path.exists():
            values=load(path)
            if 'risk'in values:continue
            if not riskfile(m,u).exists():
                missing+=1
                continue
            values.update(risk_scores(load(modelfile(m,u)),m,u))
            dump(path,values)
        else:stat(m,u)
        print(m,u,'seconds',round(time.perf_counter()-t,2),flush=True)
    print('Previously missing inputs',missing,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
