"""Training-label and frozen-network diagnostics for matched slow time."""
from period_core import *
from scipy.special import expit
SIZES=[12,24,48]
REPS=16
COUNT=4096
def channels(y,m):
    v=y[:,::(y.shape[1]//12)]
    x,b=v.transpose(2,0,1)
    u=b*np.conj(x)**m
    a=x[:,1:]*x[:,:-1].conj();c=b[:,1:]*b[:,:-1].conj()
    base=np.column_stack([abs(x),abs(b),a.real,a.imag,c.real,c.imag,u.real,u.imag])
    return np.tanh(base*.5)
def tensor(y,m,W):
    phi=channels(y,m)
    # Hidden layer followed by a zero-initialized linear head. All first-layer
    # derivatives of the regression loss vanish there.
    a=np.tanh(phi@W)
    return np.column_stack([a,np.ones(len(y))])
def summaries(gradient,score,raw):
    a=score@gradient
    r=raw@gradient
    n=len(score)
    norm=np.sum(gradient**2,axis=-1)
    scalar=score**2@norm
    return dict(mean=score.mean(),second=score@score/n,var=score.var(ddof=1),
              mean_grad_sq=(a@a-scalar)/(n*(n-1)),
              grad_var=(scalar-a@a/n)/(n-1),grad_corr=(np.dot(score*raw,norm)-a@r/n)/(n-1),
              delta_grad_sq=(np.sum((a-r)**2)-np.dot((score-raw)**2,norm))/(n*(n-1)))
def run_one(m,K,u):
    seed=1412000000+1000000*m+100000*SIZES.index(K)+1000*u
    y,q,z,bar,t,D=batch(COUNT,K,m,seed)
    w=np.random.default_rng(1411005000).standard_normal((channels(y,m).shape[1],48))*.15
    a=tensor(y,m,w);d=tensor(bar,m,w)
    out=[]
    common=dict(m=m,K=K,rep=u,records=COUNT,seed=seed)
    for j in range(2):
        raw=q[:,0,j]
        for k,key in enumerate(NAMES+['average']):
            if key=='sensor' and j==1:continue
            target=t[:,j] if key=='average' else q[:,k,j]
            r=summaries(d if key=='average' else a,target,raw)
            if key=='average':
                r['grad_corr']='';r['delta_grad_sq']=''
            out.append(dict(**common,order=j+1,kind=key,**r))
    h=q[:,0,0];s=q[:,0,1]
    metric=lambda w:float(w@w/COUNT)
    values=dict(**common,path=z[:,0].mean(),projected=z[:,1].mean(),avg=D.mean(),
        exact=metric(q[:,4,0]),cond_first=z[:,10].mean(),cond_second=z[:,11].mean(),
        residual=metric(z[:,8]),residual2=metric(z[:,9]),var1=metric(h),var2=metric(s),
        bridge_excess=metric(q[:,3,0]-q[:,4,0]),frozen_mse=metric(q[:,7,0]-q[:,4,0]),
        diag_extra=metric(q[:,4,1]-q[:,5,1]),substitution=metric(q[:,2,0]-q[:,3,0]),
        cvorthogonal=np.mean(q[:,4,0]*(h-q[:,4,0])),cvdifference=np.mean(h-q[:,4,0]),
        cvsecond=np.mean(s-q[:,5,1]),raw_mean=h.mean(),second_mean=s.mean())
    return out,values
def summarize():
    tab=table('period_train_moments');stats=table('period_projection')
    ratio=[]
    for m in range(1,4):
        for K in SIZES:
            for j in (1,2):
                x=[r for r in tab if int(r['m'])==m and int(r['K'])==K and int(r['order'])==j]
                seq=list(dict.fromkeys(r['kind']for r in x))
                def get(k,c):return np.array([float(r[c])for r in x if r['kind']==k])
                for k in seq:
                    values={}
                    for key in ('var','grad_var'):
                        a=get(k,key);b=get('path',key)
                        assert len(a)==len(b)==REPS
                        val=a.mean()/b.mean()
                        pseudo=np.array([(a.sum()-i)/(b.sum()-l) for i,l in zip(a,b)])
                        se=pseudo.std(ddof=0)*np.sqrt(len(a)-1)
                        h=student.ppf(.975,len(a)-1)*se
                        values.update({key:a.mean(),key+'_ratio':val,key+'_lo':val-h,key+'_hi':val+h})
                    ratio.append(dict(m=m,K=K,order=j,kind=k,**values))
    save('period_ratio',ratio)
    derived=[]
    for m in range(1,4):
        for K in SIZES:
            rows=[r for r in stats if int(r['m'])==m and int(r['K'])==K]
            for key in list(rows[0])[5:]:
                vals=np.array([float(r[key])for r in rows])
                a,l,h=ci(vals)
                derived.append(dict(m=m,K=K,key=key,mean=a,lo=l,hi=h))
    save('period_projection_means',derived)
def run():
    saved=[];stats=[]
    for m in range(1,4):
        for K in SIZES:
            moment=time.perf_counter()
            for j in range(REPS):
                v,z=run_one(m,K,j)
                saved.extend(v);stats.append(z)
            save('period_train_moments',saved)
            save('period_projection',stats)
            print(m,K,round(time.perf_counter()-moment,2),flush=True)
    summarize()
if __name__=='__main__':run()
