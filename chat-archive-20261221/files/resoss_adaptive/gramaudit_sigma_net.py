"""Fresh nonconvex training comparison with ordinary independent initialization.

The default environment needs NumPy, SciPy and Numba. If it lacks CPU
PyTorch, pass the Python executable of a Torch environment as the second
argument. All data transfer is in-memory and local through standard streams.
"""
from common import np,save,table,time,sys,HERE
from gramaudit_sigma_fit import CASES,TRAIN,TEST,BS,FULL
from gramaudit_sigma_results import describe,holm
from gramaudit_sigma_check import statics
from gramaudit_sigma_rb import sensor_energy,reflected_sigma,precision_quantile
from gramaudit_orbit import posterior
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from slowpair import mix,proxy,sphere,AMP
from slowpair_netgrid import digital
from slowpair_head import observation,predict
import io,json,struct,subprocess,os

BASE=3180900000
PILOT=3180892000
REPEAT=32


def sample(K,m,la,seed,train):
    n=BS
    b=la/np.sqrt(K)
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+1).uniform(-1.,1.,n)
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    p,c=observation(yp,m,la)
    q,h=observation(yn,m,la)
    if not train:
        large=np.column_stack([predict(y,m,la,**FULL)for y in (yp,yn)])
        return dict(test_t=t,test_p=p,test_c=c,test_q=q,test_h=h,large=large)
    x,latent=statics(d)
    z=gaussian(d,m,la)[2]
    up,un=proxy(x,z,t,m,la)
    g,w=observation(up,m,la)
    e,v=observation(un,m,la)
    out=dict(train_p=p,train_c=c,train_q=q,train_h=h,train_t=t,
             train_g=g,train_w=w,train_e=e,train_v=v)
    obs,spec,trend,_,rad,R=mix.frame(z,m,la/K,x=x)
    candidates=sphere(t,np.random.default_rng(seed+2))
    nodes=np.column_stack([candidates,-candidates])
    prob=np.full_like(nodes,1./6.)
    s=d[6]
    energy=sensor_energy(d)
    alt=reflected_sigma(s,energy,K)
    iid=precision_quantile(np.random.default_rng(seed+3).uniform(size=s.shape),energy,K)
    for j in (6,7):
        grid=digital(latent[:,:2],d[5],latent[:,3],j)
        val=[('anchor',s),('mirror',alt),('independent',iid)] if j==6 else [('denser',s)]
        for name,sigma in val:
            E=mix.evidence(obs,spec,trend,R,rad,sigma**2,grid)
            out[name]=np.column_stack(posterior(E,t,nodes,prob,AMP*b))
    out['average']=.5*(out['anchor']+out['mirror'])
    return out


def dataset(i,rep,pilot):
    K,m,la=CASES[i]
    key=PILOT+500*i if pilot else BASE+5000*i+120*rep
    block=dict(b=la/np.sqrt(K),seed=key,pilot=int(pilot))
    for train in (True,False):
        start=0 if train else 20
        n=TRAIN if train else TEST
        obj=[sample(K,m,la,key+start+5*j,train)for j in range(n//BS)]
        block.update({k:np.concatenate([v[k]for v in obj])for k in obj[0]})
    block['large']=block['large'].T
    meta=dict(i=i,rep=rep,K=K,m=m,la=la,seed=key,n=TRAIN,test=TEST)
    return meta,block


def call(proc,data):
    buf=io.BytesIO()
    np.savez(buf,**data)
    raw=buf.getvalue()
    proc.stdin.write(struct.pack('<Q',len(raw)))
    proc.stdin.write(raw)
    proc.stdin.flush()
    out=proc.stdout.readline()
    if not out:raise RuntimeError('CPU training failed')
    return json.loads(out)


def run(worker,python):
    pilot=worker=='pilot'
    env=dict(os.environ)
    env['CUDA_VISIBLE_DEVICES']=''
    code=[python,'-X','utf8','-B','-u',str(HERE/'gramaudit_sigma_torch.py')]
    tic=time.perf_counter()
    rows=[]
    with subprocess.Popen(code,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)as proc:
        try:
            for i in range(len(CASES)):
                if pilot and i not in (0,3,6,7):continue
                if not pilot and i%2!=int(worker):continue
                for j in range(1 if pilot else REPEAT):
                    meta,d=dataset(i,j,pilot)
                    result=call(proc,d)
                    rows.append(dict(**meta,**result))
                    if pilot or (j+1)%8==0:
                        save('gramaudit_sigma_net_'+worker,rows)
                        print(i,j,round(time.perf_counter()-tic,1),flush=True)
        finally:
            proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('CPU trainer returned an error')


def summary():
    rows=table('gramaudit_sigma_net_0')+table('gramaudit_sigma_net_1')
    assert len(rows)==len(CASES)*REPEAT
    tests=[]
    means=[]
    groups={'ordinary':'main','iid':'matched','average':'matched','denser':'matched',
            'prior':'reference','large':'reference'}
    for i,(K,m,la)in enumerate(CASES):
        r=[a for a in rows if int(a['i'])==i]
        assert sorted(int(a['rep'])for a in r)==list(range(REPEAT))
        assert all(int(a['seed'])==BASE+5000*i+120*int(a['rep']) for a in r)
        col=lambda k:np.array([float(q[k])for q in r])
        meta=dict(i=i,K=K,m=m,la=la,reps=REPEAT,n=TRAIN,test=TEST)
        row=dict(meta)
        for f in list(r[0])[list(r[0]).index('ordinary'):]:
            v=col(f)
            row[f]=v.mean()
            row[f+'_se']=v.std(ddof=1)/np.sqrt(REPEAT)
        assert col('full_check').max()<1.e-12
        means.append(row)
        for name,family in groups.items():
            v=col(name+'_gain')
            diff=col(name)-col('mirror')
            tests.append(dict(**meta,baseline=name,family=family,**describe(v),
                              relative=v.mean()/row[name],direct=diff.mean(),
                              direct_se=diff.std(ddof=1)/np.sqrt(REPEAT)))
    for family,n in (('main',8),('matched',24),('reference',16)):
        r=[x for x in tests if x['family']==family]
        assert len(r)==n
        for k in ('p_t','p_sign'):holm(r,k)
        print(family,len(r),sum(v['p_t_holm']<.05 and v['gain']>0. for v in r),
              sum(v['p_t_holm']<.05 and v['gain']<0. for v in r))
    save('gramaudit_sigma_net_means',means)
    save('gramaudit_sigma_net_tests',tests)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else sys.executable)
