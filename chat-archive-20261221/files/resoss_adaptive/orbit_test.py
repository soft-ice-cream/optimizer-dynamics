"""Decision experiment for phase-balanced learning. Streams are independent over all cluster IDs."""
from orientation import *
import harmonic_net as hn
from scipy.stats import ttest_1samp
from itertools import product
SETTINGS=[('half',.06,.5,512),('full',.06,1.,64),('short',.015,1.,512)]
REPS=24
N=3840
PRIMARY=('raw','paired','orbit4','raw5x','raw_r1','manual')
LAWS={'raw':1,'orbit2':2,'orbit3':3,'orbit4':4,'orbit5':5,'paired':3,'difference':2,
      'orbit5_gain':5,'raw_gain':1,'mix':5,'raw5x':1}
def run_training(i,j):
    name,eps,lam,n=SETTINGS[i]
    s=110000000+1000000*i+30000*j
    start=time.perf_counter()
    norm=normalizer(s+50,eps,'slim')
    rows=[dict(case=name,rep=j,method='normalization',paths=4096,steps=0,clock=time.perf_counter()-start)]
    models={};teacher={}
    rng=np.random.default_rng(s+28)
    jobs=list(LAWS)+['oracle','positive']
    for key in rng.permutation(jobs):
        t=time.perf_counter()
        total=N
        steps=60
        if key in ('oracle','positive'):
            if key=='oracle':
                p,x,z,R=hs.world(N,s+400,eps)
                a=hs.complete(p,z,R,eps)**2
                b=hs.fisher(p,x,z[:,0],R,eps)
                for k,v in [('teacher_raw',a),('teacher_smooth',b)]:
                    teacher[k]=hn.train(x,v,s+9000,steps=60,batch=480)
            else:
                x=paths(N,s+400,eps,lam,'raw')[:,0]
                teacher['positive']=hn.train(x,None,s+9000,steps=60,batch=480)
        else:
            count=LAWS[key]
            gain=.35 if key.endswith('_gain') else 0.
            law=key.split('_')[0]
            if key=='raw5x':total*=5;steps*=5;law='raw'
            if key=='mix':law='orbit5'
            z=encode(paths(total//count,s+400,eps,lam,law,gain=gain),kind='slim')
            if key=='mix':
                z=(z[0].reshape(-1,1),z[1].reshape(-1,1,z[1].shape[-1]))
                law='raw'
            models[key]=fit(z,norm,law,.3,s+9000,steps=steps,rows=480)
        rows.append(dict(case=name,rep=j,method=key,paths=total,steps=steps,clock=time.perf_counter()-t))
        if key in ('raw','paired','orbit5','orbit5_gain'):
            for reg,tag in ((.1,'_ridge'),(1.,'_r1')):
                t=time.perf_counter()
                models[key+tag]=ridge(z,norm,law,reg=reg)
                rows.append(dict(case=name,rep=j,method=key+tag,paths=total,steps=0,clock=time.perf_counter()-t))
    return (models,teacher,norm),rows
def encode_output(X,trained):
    models,teacher,norm=trained
    q=representation(X,kind='slim')
    out={key:forward(q,w,norm) for key,w in models.items()}
    H,f=hn.path_features(X)
    for key,t in teacher.items():
        y=sc.forward((f-t['mx'])/t['sx'],t['w'])[0]*t['sy']+t['my']
        out[key]=H*(y[:,0]+1j*y[:,1])
    app=hn.handcrafted(X)
    out.update(manual=app['cross'],swap=app['swap'],phase2=app['phase_lock2'])
    assert all(np.isfinite(y).all() for y in out.values())
    return {k:out[k] for k in sorted(out)}
def decisions(Z,n,seed,randomize=False):
    # A full group rotation is common to all second harmonic tests and all channels in a record.
    rng=np.random.default_rng(seed)
    m=Z.reshape(-1,n,Z.shape[1])
    if randomize:m=m*np.exp(2j*np.pi*rng.random((*m.shape[:2],1)))
    phases=np.exp(2j*np.pi*rng.random((len(m),99,n)))
    val=m.sum(1)
    z=phases@m
    known=(1+(z.real>=val[:,None].real).sum(1))
    unknown=(1+(abs(z)>=abs(val[:,None])).sum(1))
    return np.stack([known,unknown],1).astype(np.uint8)
def test_case(i,j,trained):
    name,eps,lam,n=SETTINGS[i]
    s=120000000+20000000*i+500000*j
    out={}
    for k in range(4):
        stress=k>=2;on=bool(k%2)
        size=32768 if k==1 else 16384
        seed=s+k*100000
        X=hs.measured(size,seed,eps,stress,on,lam)
        for env in (['stress'] if stress else ['std','opposed']):
            if env=='std' or env=='stress':Z=X
            else:
                r=np.random.default_rng(seed+29000)
                scale=.35*r.choice([-1.,1.],size=(size,1,1))
                Z=X*np.exp(.5*scale*CLOCK[None,:,None]/11*np.array([1.,-1.]))
            pred=encode_output(Z,trained)
            vals=np.column_stack(list(pred.values()))
            out[env+str(int(on))]=decisions(vals,n,seed+30000)
            if env=='std' and on:out['offset1']=decisions(vals,n,seed+34000,True)
    return list(pred),out
def validate():
    g=np.random.default_rng(109900000)
    z=g.normal(size=(64,5))+1j*g.normal(size=(64,5))
    seed=109901000
    a=decisions(z,32,seed)
    L=np.exp(2j*np.pi*np.random.default_rng(seed).random((2,99,32)))
    for i,j in product(range(2),range(5)):
        v=z[i*32:(i+1)*32,j]
        z0=v.sum();p=np.array([(v*t).sum() for t in L[i]])
        assert int(a[i,0,j])==int((p.real>=z0.real).sum())+1
        assert int(a[i,1,j])==int((abs(p)>=abs(z0)).sum())+1
    assert np.array_equal(a[:,1],decisions(z*np.exp(.827j),32,seed)[:,1])
    assert (decisions(0*z,32,seed)==100).all()
    record('orbit_randomization',dict(groups=2,features=5,invariant=True))
def build(i,j):
    name=SETTINGS[i][0]
    dst=ROOT/'angular'
    dst.mkdir(exist_ok=True)
    outfile=dst/f'{name}_{j:02d}.npz'
    if outfile.exists():
        with np.load(outfile,allow_pickle=False) as q:
            assert len(q['names'])==25 and len(q['duration'])==22 and len(q['std1'])==32768//SETTINGS[i][-1]
        return
    start=time.perf_counter()
    trained,clocks=run_training(i,j)
    keys,p=test_case(i,j,trained)
    assert len(keys)==25,(len(keys),keys)
    assert len(clocks)==22,(len(clocks),clocks)
    data=dict(**p,names=keys,train_methods=[u['method'] for u in clocks],duration=[u['clock'] for u in clocks],
            paths=[u['paths'] for u in clocks],steps=[u['steps'] for u in clocks])
    if j==0:
        for key,v in trained[0].items():
            if isinstance(v,list):data.update({f'net__{key}__{a}':u for a,u in enumerate(v)})
            else:data['ridge__'+key]=v
        data['mean'],data['sd']=trained[2]
        for key,V in trained[1].items():
            for a,u in enumerate(V['w']):data[f'teacher__{key}__{a}']=u
            for a in ('mx','my','sx','sy'):data['teacher__'+key+'__'+a]=V[a]
    np.savez_compressed(outfile,**data)
    v=(p['std1'][:,0]<=5).mean(0)
    print(name,j,round(time.perf_counter()-start,1),{k:round(float(v[keys.index(k)]),3)
        for k in ('orbit5','raw','paired','raw5x','teacher_smooth','manual')},flush=True)
def summary(count=REPS):
    stats=[];times=[];diff=[];seedstats=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        cells={}
        for j in range(count):
            f=ROOT/'angular'/f'{name}_{j:02d}.npz'
            if not f.exists():continue
            with np.load(f,allow_pickle=False) as obj:
                keys=list(obj['names'])
                for key,l,k,t in zip(obj['train_methods'],obj['paths'],obj['steps'],obj['duration']):
                    times.append(dict(case=name,rep=j,method=key,paths=l,steps=k,clock=t))
                for env in ('std0','std1','stress0','stress1','opposed0','opposed1','offset1'):
                    B=obj[env]
                    assert B.min()>0 and B.max()<=100
                    for idx,m in enumerate(('calibrated','group_unknown')):
                        v=(B[:,idx]<=5).mean(0)
                        cells.setdefault((env,m),[]).append(v)
                        seedstats.extend([dict(case=name,rep=j,env=env,mode=m,key=k,rate=x,groups=len(B)) for k,x in zip(keys,v)])
        for (env,m),v in cells.items():
            if len(v)<2:continue
            A=np.array(v)
            nrep=len(v)
            for z,key in enumerate(keys):
                rate,lo,hi=ci(A[:,z])
                stats.append(dict(case=name,n=n,env=env,mode=m,method=key,reps=nrep,rate=rate,low=lo,high=hi))
                if key=='orbit5':continue
                h=A[:,keys.index('orbit5')]-A[:,z]
                d,a,b=ci(h)
                p=ttest_1samp(h,0.).pvalue if h.std()>1.e-14 else (1. if abs(d)<1.e-14 else 0.)
                primary=int(env=='std1' and m=='calibrated' and key in PRIMARY)
                diff.append(dict(case=name,n=n,env=env,mode=m,other=key,reps=nrep,delta=d,low=a,high=b,wins=(h>0).sum(),
                            p=p,primary=primary,holm=''))
    if not stats:return
    primary=sorted([d for d in diff if d['primary']],key=lambda d:d['p'])
    mx=0.
    if len(primary)==18 and min(v['reps'] for v in primary)==REPS:
        for j,r in enumerate(primary):
            mx=max(mx,min(1.,(len(primary)-j)*r['p']))
            r['holm']=mx
    save('orbit_test',stats);save('orbit_differences',diff)
    save('orbit_branches',seedstats);save('orbit_times',times)
def run():
    validate()
    for j in range(REPS):
        for i in range(len(SETTINGS)):build(i,j)
        if j in (5,11,17):summary()
    summary()
if __name__=='__main__':run()
