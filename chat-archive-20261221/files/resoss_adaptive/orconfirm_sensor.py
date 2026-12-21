"""Fresh shortest-duration test sample. Independent of simulator score labels."""
from orconfirm_report import *
from scipy.stats import binom
SENSOR_HASH='D4C3AB95B9C2E9C843891B98C56995A538C06575E37F533D78AB5E792A6478AD'
PAIRS=('gain_sensor','gain_replay','gain_hard','mse_sensor','mse_replay','mse_hard')
SHORTEST=[c for c in DESIGN if c[1]==0]
def sensor_seed(c):
    m,i,u=c
    assert i==0
    return 2080000000+2000000*(m-1)+50000*u
def validate():
    check_design()
    assert max(base(c)+11000+NTEST//BATCH-1 for c in DESIGN)<2080000000
    values=[sensor_seed(c)+j+k for c in SHORTEST for j in range(NTEST//BATCH)for k in (0,1000)]
    assert len(set(values))==len(values)
    assert min(values)>=2080000000 and max(values)<2090000000
    text1=(HERE/'orconfirm_sensor.md').read_bytes().replace(b'\r\n',b'\n')
    assert SENSOR_HASH in [hashlib.sha256(src).hexdigest().upper()for src in (text1,text1.replace(b'\n',b'\r\n'))]
def artifact(c):
    return ROOT/'orconfirm_sensor'/key(c)
def test_design(c):
    from period_bounded import simulate
    m,i,u=c
    tau=DURATIONS[i]
    batches=[]
    for j in range(NTEST//BATCH):
        d,t=sample(m,sensor_seed(c)+j,tau)
        eps=d[-1][...,0]+1j*d[-1][...,1]
        yn=simulate(d,m,0.,tau)[0]
        row=[t,yn]
        for s in (t,-t):
            y=simulate(d,m,s,tau)[0]
            # Eps is the standard sensor noise shared by both simulations.
            h=(y-yn)/d[6][:,None,:]
            d2=np.sum(abs(h)**2,axis=(1,2))
            l=np.sum((h*eps.conj()).real,axis=(1,2))
            wt=np.tanh(.5*l+.25*d2)
            wn=np.tanh(.5*l-.25*d2)
            if j==0:
                # Direct log likelihood ratios using the two Gaussian densities.
                def w(z):
                    a=-.5*np.sum(abs(z-h)**2,axis=(1,2))
                    b=-.5*np.sum(abs(z)**2,axis=(1,2))
                    return np.exp(a-np.logaddexp(a,b))-np.exp(b-np.logaddexp(a,b))
                assert max(abs(w(eps+h)-wt).max(),abs(w(eps)-wn).max())<5.e-12
            row.extend([y,wt,wn,d2])
        batches.append(row)
    return [np.concatenate(col)for col in zip(*batches)]
def evaluate(c):
    m,i,u=c
    cfg=load(fitted(c))
    assert cfg['hash']==HASH and cfg['seed']==base(c)
    t,zero,*data=test_design(c)
    def contrast(y):
        x=pr.features(y,m,DURATIONS[i])
        b=np.stack([head(x,cfg[k])for k in ('reduced','minimum')])
        z,err,order=precise(x,b)
        assert err.max()<1.e-9
        # reduced - minimum. Difference in MSE is reversed at the end.
        return b[0]-b[1],z[0,:,0]-z[1,:,0],z[0,:,1]-z[1,:,1],z[0,:,1]+z[1,:,1]
    a0,_,m0,_=contrast(zero)
    v=[]
    scale=[]
    for j,s in enumerate((t,-t)):
        y,w,v0,d2=data[4*j:4*j+4]
        a,z,mu,b=contrast(y)
        def gain(d):
            return (d*pol(s)).sum(1)-z
        def mse(d):
            return 2.*s*d-mu*b
        v.append(np.column_stack([gain(w[:,None]*a+v0[:,None]*a0),gain(a-a0),gain(a),
                                  mse(w*mu+v0*m0),mse(mu-m0),mse(mu)]))
        scale.append(np.array([d2.mean(),d2.max(),np.mean(.5*(w**2+v0**2)),np.mean(.25*d2+.0625*d2**2)]))
    v=.5*(v[0]+v[1])
    assert np.isfinite(v).all()
    dump(artifact(c),dict(hash=SENSOR_HASH,seed=sensor_seed(c),case=c,cols=np.array(PAIRS),
            stat=v.mean(0),cov=np.cov(v.T),n=NTEST,scale=np.stack(scale)))
def run(worker=0,total=1):
    validate()
    for j,c in enumerate(SHORTEST):
        if j%total!=worker or artifact(c).exists():continue
        t=time.perf_counter()
        evaluate(c)
        if j%(3*total)<total:print(j,c,round(time.perf_counter()-t,3),flush=True)
def report():
    validate()
    rows=[];stats=[];comp=[]
    cutoff=max(k for k in range(1,R//2+1)if 2*binom.cdf(k-1,R,.5)<=.05/6)
    print('median cutoff',cutoff,'coverage at least',1.-12*binom.cdf(cutoff-1,R,.5))
    for m in (1,2,3):
        z=[];cov=[]
        for u in range(R):
            c=(m,0,u)
            d=load(artifact(c))
            assert d['hash']==SENSOR_HASH and d['seed']==sensor_seed(c)and tuple(d['cols'])==PAIRS
            assert d['n']==NTEST
            a=d['scale']
            rows.append(dict(m=m,u=u,seed=sensor_seed(c),distance2=a[:,0].mean(),maxd2=a[:,1].max(),
                             w2=a[:,2].mean(),bound=a[:,3].mean(),**dict(zip(PAIRS,d['stat']))))
            z.append(d['stat']);cov.append(d['cov'])
        z=np.array(z);V=np.mean(cov,axis=0)
        for j,k in enumerate(PAIRS):
            s=np.sort(z[:,j])
            stats.append(dict(m=m,metric=k,median=np.median(s),median_low=s[cutoff-1],median_high=s[-cutoff],
                        trial_se=np.sqrt(V[j,j]/NTEST),hard_ratio=np.sqrt(V[j,j]/V[(2 if j<3 else 5),(2 if j<3 else 5)]),
                        **tests(z[:,j])))
            if j in (0,3):
                for k in (j+1,j+2):
                    comp.append(dict(m=m,first=PAIRS[j],second=PAIRS[k],**tests(z[:,j]-z[:,k])))
    for j in range(3):
        block=stats[j::3]
        assert len(block)==6
        holm(block)
        holm(block,'sign','holm_sign')
    holm(comp)
    save('orconfirm_sensor_runs',rows);save('orconfirm_sensor_main',stats);save('orconfirm_sensor_consistency',comp)
    print('sensor rows')
    for x in stats[::3]:print(*(x[k]for k in ('m','metric','delta','lo','hi','median_low','median_high','plus','holm','hard_ratio')))
    print('consistency rejections',sum(r['holm']<.05 for r in comp))
if __name__=='__main__':
    {'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
