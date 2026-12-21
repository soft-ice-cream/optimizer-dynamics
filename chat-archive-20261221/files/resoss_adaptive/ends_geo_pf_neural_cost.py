"""Isolated CPU training and deployment costs for the fixed neural study."""
from common import np,sys,time,table,save,ROOT
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
import ends_geo_pf_neural as nn
from ends_geo_pf_neural import transport,sm,en,latent,extract,analytic
from ends_geo_dev import DESIGN

KEYS=(*nn.SINGLE,*nn.PAIRED)
CASES=(0,3,7,10,12,15)
SIZES=(512,2048)
REPS=8

def isolated(i,key,n,seed,same=False):
    m,K,c=DESIGN[i];tau=c/K
    paired=key in nn.PAIRED
    z=n//(1+int(paired))
    d=draws(n if same else z,K,m,seed)
    if same and paired:d=tuple(q[:z]for q in d)
    rng=np.random.default_rng(seed+1)
    M=np.ones(n)
    if paired:
        if key=='pair':
            b=transport.feedback.bundle(d,m,tau,np.random.default_rng(seed+2),kind='average',cap=1.)
            y,M,r=transport.feedback.pair(b)
            T=M*r
        else:
            p=simulate(d,m,AMP,tau)[0]
            a=simulate(d,m,-AMP,tau)[0]
            y=np.concatenate([p,a])
            if key=='crn':T=np.r_[np.ones(z),-np.ones(z)]
            elif key=='sensorcrn':
                dist=(p-a)/d[6][:,None,:]
                noise=d[9][:,:,:,0]+1j*d[9][:,:,:,1]
                e=.25*np.sum(abs(dist)**2,(1,2))
                h=.5*np.sum((noise.conj()*dist).real,(1,2))
                T=np.tanh(np.r_[h+e,h-e])
            else:raise KeyError(key)
    elif key=='smooth':
        y,M,T=sm.labels(d,m,tau,seed+1,sweeps=2,local=True,chunk=64)
    elif key=='causal':
        y,M,v,s=transport.anchor(d,m,tau,rng,'prior')
        T=np.tanh(transport.dual.paired(y,v['slots'],v['x'],d[7],d[8],s,m,tau)['odd'])
    else:
        s=np.where(rng.random(n)<.5,1.,-1.)
        y,q,_=simulate(d,m,AMP*s,tau)
        if key=='hard':T=s
        elif key=='thermal':T=np.tanh(AMP*latent.heat(d,q,m,AMP*s,tau)[0])
        elif key=='sensor':
            a=simulate(d,m,-AMP*s,tau)[0]
            delta=(y-a)/d[6][:,None,:]
            noise=d[9][:,:,:,0]+1j*d[9][:,:,:,1]
            shift=.25*np.sum(abs(delta)**2,(1,2))
            h=.5*np.sum((noise.conj()*delta).real,(1,2))
            T=np.tanh(s*(h+shift))
        elif key in ('local','implicit'):T=np.tanh(analytic(key,y,m,tau))
        else:raise KeyError(key)
    return extract(y,m,tau),M,T,paired

def consistency(i,seed,n=128):
    full=nn.records(i,seed,n,True)
    rows=[]
    for key in KEYS:
        x,M,T,p=nn.examples(full,key,n)
        a,N,U,q=isolated(i,key,n,seed,same=True)
        err=max(np.max(abs(x[k]-a[k]))for k in x)
        wt=np.max(abs(M-N));target=np.max(abs(T-U))
        assert max(err,wt,target)<1.e-8 and p==q,(i,key,err,wt,target)
        rows.append(dict(i=i,key=key,n=n,seed=seed,feature=err,weight=wt,target=target))
    return rows

def cost(i,u,n,key,y,seed):
    m,K,c=DESIGN[i];tau=c/K;b=c/np.sqrt(K)
    start=time.perf_counter();p0=time.process_time()
    if key in KEYS:
        x,M,T,p=isolated(i,key,n,seed)
        t1=time.perf_counter()
        model=en.neural(x,M,T,b,seed+4,paired=p,**nn.CFG)
        t2=time.perf_counter();p2=time.process_time()
        pred=en.predict(extract(y,m,tau),model)
    else:
        t1=t2=start;p2=p0
        if key=='skip':pred=extract(y,m,tau)['mixed']*AMP*b
        elif key.startswith('analytic_'):pred=analytic(key[9:],y,m,tau)
        else:raise KeyError(key)
    end=time.perf_counter();p3=time.process_time()
    assert np.isfinite(pred).all()
    return dict(i=i,m=m,K=K,c=c,u=u,n=n,key=key,seed=seed,ntest=len(y),
                data=t1-start,fit=t2-t1,total=t2-start,cpusec=p2-p0,
                deploy=1.e6*(end-t2)/len(y),cpuus=1.e6*(p3-p2)/len(y))


def run():
    rows=[];chk=[]
    for i in CASES:
        tic=time.perf_counter()
        m,K,c=DESIGN[i];tau=c/K
        start=3008920000+10000*i
        chk.extend(consistency(i,start))
        save('ends_geo_pf_neural_cost_check',chk)
        seq=[(n,k)for n in SIZES for k in KEYS]
        seq.extend((0,k)for k in ('skip','analytic_local','analytic_implicit'))
        for u in range(REPS+1):
            seed=start+100*(u+1)
            e=draws(512,K,m,seed+20)
            y=transport.anchor(e,m,tau,np.random.default_rng(seed+21),'prior')[0]
            for off in np.random.default_rng(seed+30).permutation(len(seq)):
                n,k=seq[off]
                row=cost(i,u,n if u else min(128,n),k,y,seed)
                if u:rows.append(row)
        save('ends_geo_pf_neural_cost',rows)
        print('cost',i,round(time.perf_counter()-tic,1),flush=True)
    report()

def report():
    rows=table('ends_geo_pf_neural_cost')
    checks=table('ends_geo_pf_neural_cost_check')
    assert len(checks)==len(CASES)*len(KEYS)
    for x in checks:assert max(float(x[k])for k in ('feature','weight','target'))<1.e-8
    groups={}
    assert len(rows)==len(CASES)*REPS*(len(KEYS)*len(SIZES)+3)
    for x in rows:
        t=(int(x['i']),int(x['n']),x['key'])
        groups.setdefault(t,[]).append(x)
    result=[]
    for (i,n,key),d in sorted(groups.items()):
        assert i in CASES and sorted(int(x['u'])for x in d)==list(range(1,REPS+1))
        m,K,c=DESIGN[i]
        out=dict(i=i,m=m,K=K,c=c,n=n,key=key,records=REPS)
        for k in ('data','fit','total','cpusec','deploy','cpuus'):
            v=np.array([float(x[k])for x in d])
            assert np.isfinite(v).all()and v.min()>=0.
            out[k]=np.median(v)
            out[k+'_q1']=np.quantile(v,.25);out[k+'_q3']=np.quantile(v,.75)
        result.append(out)
    save('ends_geo_pf_neural_cost_summary',result)

if __name__=='__main__':
    if sys.argv[1]=='run':nn.configure();run()
    elif sys.argv[1]=='report':report()
    else:raise ValueError('Use run or report.')
