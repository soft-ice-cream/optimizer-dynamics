"""Balanced binary experiment. Physical training, exact paired validation and observation layers."""
from common import *
from posterior_gate import AMP
from period_store import dump,load

BLOCK=512
SETTINGS=[(K,m,la)for K,la in ((12,.03),(12,.36),(12,1.),(48,.1),(48,1.),(12,8.64))for m in(1,2,3)]
PILOT=[0,2,4,6,8,9,11,13,14,15,17]

def seed(i,j,pilot):
    if not(0<=i<len(SETTINGS)and 0<=j<50):raise ValueError('Bad problem or replicate.')
    return (2710000000 if pilot else 2750000000)+i*1000000+j*20000
def trial(i,j,pilot,part):
    return ROOT/('ends_study_'+part)/('%s_%02d_%02d.npz'%('dev'if pilot else'main',i,j))
def read_trial(i,j,pilot,part):
    d=load(trial(i,j,pilot,part))
    assert d['runseed']==seed(i,j,pilot)and d['case']==i
    return d
DROP={'anchor':dict(mode='none'),'thermal':dict(angular=False),'nopush':dict(force=False)}
def trainset(N,K,m,la,key,*,large=None,purpose='all',modes=False,extra=False):
    """N true solves for each training rule. A teacher pairs two trajectories per anchor."""
    import ends_data as ed
    import ends_feedback as fb
    import ends_audit_local as sup
    import ends_layer as front
    import origin_project as flow
    from period_core import draws
    from period_bounded import simulate
    from ends_fit import unique
    if N%1024:raise ValueError('Use a positive multiple of 1024.')
    if large is None:large=N
    tau=la/K
    if large%512 or large<N or large>16384:raise ValueError('Bad pool size')
    features=front.extract
    chunks=[[],[],[],[],[]]
    for j in range(large//BLOCK):
        k=key+64*j
        if j*BLOCK>=N and purpose!='all':break
        d=draws(BLOCK,K,m,k)
        if purpose in ('all','pair')and 2*j*BLOCK<N:
            bb=fb.bundle(d,m,tau,np.random.default_rng(k+1),kind='average',cap=1.)
            x,y=[features(bb[r],m,tau)for r in ('p','a')]
            pack=dict(xp=x,xa=y,mass=bb['M'],w=bb['w'],wneg=bb['wneg'],s=bb['s'],Tp=bb['Tp'],Ta=bb['Ta'],
                     diag=bb['info'],diff=bb['shift'])
            if extra:
                for tag,opts in DROP.items():
                    bt=fb.bundle(d,m,tau,np.random.default_rng(k+1),kind='average',cap=1.,**opts)
                    pack[tag+'p']=features(bt['p'],m,tau)
                    pack[tag+'a']=features(bt['a'],m,tau)
                    pack[tag+'l']={r:bt[r]for r in ('M','w','wneg','s','Tp','Ta','info','shift')}
            chunks[0].append(pack)
        z=np.where(np.random.default_rng(k+2).random(BLOCK)<.5,1.,-1.)
        if purpose=='all'and j*BLOCK<N or purpose=='crn' and 2*j*BLOCK<N:
            std=ed.endpoints(d,m,tau,features=False)
            p=features(std.pop('yp'),m,tau)
            a=features(std.pop('yn'),m,tau)
            chunks[1].append(dict(p=p,a=a,z=z,**std))
        if purpose in ('hard','rb','teacher') or (purpose=='all' and j*BLOCK>=N):
            t=z*AMP
            y,q,_=simulate(d,m,t,tau)
            x=features(y,m,tau)
            lab=np.tanh(AMP*ed.heat(d,q,m,t,tau)[0])if purpose!='hard'else np.zeros_like(t)
            chunks[2].append(dict(U=x,Z=z,rb=lab))
        if (purpose=='all' and j*BLOCK<N)or purpose=='teacher':
            if purpose=='all':
                w=ed.endpoints(d,m,tau,features=False)if modes else None
                # Reconstruct only the sign that is selected for distillation.
                y=simulate(d,m,z*AMP,tau)[0]
                match=unique(p,a,z>0.)
                if modes:
                    assert max(abs(y-np.where((z>0)[:,None,None],w['yp'],w['yn'])).ravel())<1.e-12
                    u=features(y,m,tau)
                    assert max(abs(match[k]-u[k]).max() for k in u)<1.e-8
            target=np.tanh(sup.predict(y,m,tau))
            cheap=np.tanh(sup.predict(y,m,tau,thermal=1,clock=2,sensor=5))
            chunks[3].append(dict(expert=target,cheap=cheap))
        if purpose in ('all','origin')and j*BLOCK<N:
            t=np.random.default_rng(k+3).uniform(-AMP,AMP,BLOCK)
            y,q,_=simulate(d,m,t,tau)
            H,D=ed.heat(d,q,m,t,tau)
            M=ed.ratio(H,D)
            yy,L=flow.labels(d,m,t,tau)
            if abs(yy-y).max()>1.e-9:raise ArithmeticError('wrong observation')
            chunks[4].append(dict(x=features(y,m,tau),L=dict(origin=L['origin'],joint=L['joint'],
                                   alice=M*np.tanh(AMP*H)/AMP),M=M))
    data={}
    for pieces in chunks:
        if pieces:data.update(ed.stack(pieces))
    if purpose=='all':
        x=unique(data['p'],data['a'],data['z']>0)
        rb=np.where(data['z']>0,data['hp'],data['hn'])
        if large>N:
            data.update(U=ed.stack([x,data['U']]),Z=np.r_[data['z'],data['Z']],rb=np.r_[rb,data['rb']])
        else:data.update(U=x,Z=data['z'],rb=rb)
        if not extra:data.update({k:{r:v[:N//2]for r,v in data[k].items()}for k in ('p','a')})
    return data
def testset(n,K,m,la,key,atlas=True,summary=False):
    import ends_data as ed
    import ends_audit_local as sup
    import ends_features as old
    import ends_layer as front
    from period_core import draws
    if n%512 or n>65536:raise ValueError
    tau=la/K;b=AMP*la/np.sqrt(K)
    chunks=[]
    for j in range(n//BLOCK):
        d=draws(BLOCK,K,m,key+10000+j)
        w=ed.endpoints(d,m,tau,features=False)
        r={k:w[k]for k in ('sp','sn')}
        for k,h in (('p','yp'),('a','yn')):
            y=w[h]
            x=front.extract(y,m,tau)
            ref=dict(plug=x['mixed']*b,cheap=sup.predict(y,m,tau,thermal=1,clock=2,sensor=5),
                     expert=sup.predict(y,m,tau))
            if atlas:
                line=old.geometry(y,m,tau)
                ref.update(linear=line['linear']*b,old=line['mixed']*b,external=ed.external(y,m,tau))
            if not summary:r[k]=x
            r['ref'+k]=ref
        chunks.append(r)
    return ed.stack(chunks)

def collect(groups,reps,n,ntest,pilot=True,worker=0,total=1,large=2048):
    for j in range(reps):
        for i in groups:
            if (j*len(groups)+groups.index(i))%total!=worker:continue
            a=trial(i,j,pilot,'train_cache')
            if a.exists():continue
            K,m,la=SETTINGS[i]
            s=seed(i,j,pilot)
            start=time.perf_counter()
            tr=trainset(n,K,m,la,s,large=large,extra=not pilot)
            diag=tr['diag']
            if not all(np.isfinite(q).all() for v in tr.values()for q in(v.values()if isinstance(v,dict)else(v,))):raise ArithmeticError
            tr.update(case=i,runseed=s)
            if pilot and not trial(i,0,pilot,'test_cache').exists():
                te=testset(ntest,K,m,la,seed(i,0,pilot),False)
                dump(trial(i,0,pilot,'test_cache'),dict(te,case=i,runseed=seed(i,0,pilot)))
            dump(a,tr)
            print(i,K,m,la,j,round(time.perf_counter()-start,2),round(diag[:,4].max(),3),flush=True)
def check():
    from ends_network import arrays
    rows=[]
    for i in (0,1,2,10,16,17):
        K,m,la=SETTINGS[i]
        s=seed(i,12,True)
        w=trainset(1024,K,m,la,s,large=2048,modes=True)
        err={}
        for k in ('pair','crn','rb','hard','origin','teacher'):
            x=trainset(1024 if k not in('rb','hard')else 2048,K,m,la,s,purpose=k)
            err[k]=max(abs(p-v).max() for key,q in x.items()if k!='hard'or key!='rb'
                for p,v in ([(q[l],w[key][l][:len(q[l])])for l in q]if isinstance(q,dict)else[(q,w[key][:len(q)])]))
        print(i,err,flush=True)
        assert max(err.values())<1.e-8
        rows.append(dict(i=i,**err))
    save('ends_study_check',rows)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='pilot':collect(PILOT,4,2048,8192,True,*map(int,sys.argv[2:]))
    elif sys.argv[1]=='run':collect(list(range(len(SETTINGS))),24,2048,8192,False,*map(int,sys.argv[2:]),large=8192)
    else:raise KeyError(sys.argv[1])
