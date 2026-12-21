"""Fast physics skip and its odd-in-coupling linear and neural calibrators."""
from ends_study import *
import ends_network as en
COST=2048
def vectors(d,key,N):
    if key in DROP:
        v=d[key+'l']
        w=dict(xp=d[key+'p'],xa=d[key+'a'],mass=v['M'],**v)
        return en.arrays(w,'pair',N//2)
    if key in ('hard','rb','expert','cheap'):
        y=d['Z'] if key=='hard'else d[key]
        x=en.subset(d['U'],slice(N))
        return x,np.ones(N),y[:N],False
    n=N//2 if key in ('pair','pair_hard','pair_half','crn','crn_rb','crn_sensorRB','single')else N
    return en.arrays(d if 'L'in d else dict(d,L={}),key,n)
def train(d,key,N,b,s,kind='ridge',base='plug',**kw):
    x,M,T,paired=vectors(d,key,N)
    q=len(M)
    if q!=len(T)or len(x['mixed'])!=q or q*(1+int(key=='single'))!=N:raise ValueError('training size')
    if not np.isfinite([T,M]).all()or M.min()<0.:raise ArithmeticError(key)
    if kind=='ridge':c=en.fit(x,M,T,b,**kw)
    elif kind=='net':c=en.neural(x,M,T,b,s,paired=paired,**kw)
    else:raise ValueError('unknown network type')
    c.update(method=key,kind=kind,base=base,n=N,weight_mean=np.mean(M),weight_max=M.max(),
                  target_sq=np.mean(T*T)/(AMP*b)**2,paired=int(paired))
    return c
def predict(x,c):
    return en.predict(x,c)
def r(ridge=.05,aug=0,skip=True):return dict(kind='ridge',ridge=ridge,aug=aug,skip=skip)
def f(penalty=.2,lr=.001,steps=80,width=12,skip=True):
    return dict(kind='net',penalty=penalty,lr=lr,steps=steps,width=width,skip=skip)
PILOT_SPECS={
 'reg':r(.05),'light':r(.5),'none':r(.005),'strong':r(2.),'aug':r(.5,1),'free':r(.05,0,False),
 'net':f(),'low':f(.2,.0006,64,8),'high':f(0.,.0015,128),'deep':f(.1,.0018,200,20),
 'scratch':f(.05,.002,240,12,False),'linear':r(.005,1),'moderate':r(.05,1),
 'guard':r(2.,1)}
def development(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for i in PILOT:
        K,m,la=SETTINGS[i]
        path=trial(i,0,True,'test_cache')
        if not path.exists():continue
        v=read_trial(i,0,True,'test_cache')
        b=la/np.sqrt(K)
        def score(j,k,name,p,a):
            vals=en.score(p,a,v,(AMP*b)**2)
            pred=v['refp']['expert'];an=v['refa']['expert']
            err=np.mean(.5*((p-pred)**2+(a-an)**2))/(AMP*b)**2
            rows.append(dict(i=i,K=K,m=m,la=la,j=j,key=k,mode=name,dist=err,**vals))
        for k in v['refp']:score(-1,k,'base',v['refp'][k],v['refa'][k])
        for j in range(4):
            if j%total!=worker or not trial(i,j,True,'train_cache').exists():continue
            tr=read_trial(i,j,True,'train_cache');start=time.perf_counter()
            for k in ('pair','crn','rb','hard','crn_sensorRB','expert','cheap','pair_hard',
                      'pair_half','single','crn_rb','origin','joint','alice'):
                for mode,cfg in PILOT_SPECS.items():
                    if k not in ('pair','crn','expert')and mode not in ('reg','light','net','low','high','moderate'):continue
                    c=train(tr,k,COST,b,seed(i,j,True)+6000,**cfg)
                    p,a=[predict(v[t],c)for t in ('p','a')]
                    score(j,k,mode,p,a)
            print(i,j,round(time.perf_counter()-start,2),flush=True)
        save('ends_learn_dev_'+str(worker),rows)
if __name__=='__main__':development(*map(int,sys.argv[1:]))
