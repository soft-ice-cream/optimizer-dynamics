"""Sequential paired experiment, including calibration and posterior risk audits."""
from physics import *
import csv,json,time
from scipy.special import expit,ndtr
from pathlib import Path
import argparse
def write(k,rows):
    with (OUT/f'{k}.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def proj(b,a,c):
    return np.clip(b,np.minimum(a,c),np.maximum(a,c))

def interval(mu,v,m2,v2,p,alpha=.1):
    # Equal-tail interval of the two-component conditional Gaussian mixture.
    def quantile(q):
        a=np.minimum(mu-5*np.sqrt(v),m2-5*np.sqrt(v2))
        b=np.maximum(mu+5*np.sqrt(v),m2+5*np.sqrt(v2))
        for _ in range(22):
            x=(a+b)/2
            f=p*ndtr((x-mu)/np.sqrt(v))+(1-p)*ndtr((x-m2)/np.sqrt(v2))
            a,b=np.where(f<q,x,a),np.where(f<q,b,x)
        return (a+b)/2
    return quantile(alpha/2),quantile(1-alpha/2)

def se(x):
    return x.std(ddof=1)/np.sqrt(len(x))
def paired(x,n):
    x=x.reshape(-1,2,n)
    return x.mean(axis=0)
def tag(panel,pos):
    return dict(panel=panel,pos=pos)

def world(dr,pos,panel):
    a,r,y=observations(dr,pos)
    n=y.shape[1]//2
    moments=history(a,r,pos)
    own=conditional(history(a,r,pos,True),a,pos,update=False)[0]
    b,bv,_=conditional(moments,a,pos,update=False)
    null=conditional(moments,a,pos,sign=0)[0]
    mu,v,ll=conditional(moments,a,pos,1)
    m2,v2,l2=conditional(moments,a,pos,-1)
    logit=ll-l2
    p=expit(logit)
    pred=lambda q: m2+q*(mu-m2)
    opt=pred(p)
    high=pred(expit(logit+np.log(9)))
    low=pred(expit(logit-np.log(9)))
    hard=pred(p>=.5)
    full=proj(b,mu,m2)
    limited=proj(b,low,high)
    oracle=np.concatenate([mu[:,:n],m2[:,n:]],1)
    result=dict(self_history=own,open=b,independent=null,old=mu,hard=hard,
                mix50=opt,mix90=high,protect_all=full,protect_10_90=limited,
                protect_independent=proj(null,mu,m2),oracle=oracle)
    if pos==0:
        assert np.array_equal(a[:,:n],a[:,n:])
        assert np.max(abs(ll-l2))<1e-9
        # Retain the initial cross-covariance: conditioning on z can still
        # refine the inherited state, even with no sign information.
        assert np.max(abs(opt-null))<1e-9
        assert np.max(abs(proj(null,mu,m2)-null))<1e-9
    # For each true sign, worst conditional excess plus squared movement <= 0.
    slack=max(np.max((full-m)**2-(b-m)**2+(full-b)**2) for m in (mu,m2))
    assert slack<1e-10
    base=np.tile((v+v2)/2,(1,2*n))
    gap=(mu-m2)**2
    price=p*(1-p)*gap
    hardcost=np.minimum(p,1-p)**2*gap
    label=(np.arange(n*2)<n)[None,:]
    right=np.where(p==.5,.5,(p>.5)==label)
    d=tag(panel,pos)
    for sl,kind in [(slice(None),'all'),(slice(-1,None),'end')]:
        em=lambda x:float(x[sl].mean())
        diag.append(dict(**d,part=kind,accuracy=em(right),oracle_floor=em(base),ambiguity=em(price),
            posterior_mse=em(price+base),hard_extra=em(hardcost),mean_disagreement_sq=em(gap),
            open_analytic=em(bv),mass_no_move=em(abs(full-b)<1e-10),max_slack=slack))
    if panel=='nominal':
        for meth,expected in [('mix50',base+price),('hard',base+price+hardcost),('oracle',base),('open',bv+np.zeros_like(y))]:
            residue=paired((result[meth]-y)**2-expected,n).mean(0)
            checks.append(dict(pos=pos,method=meth,err=residue.mean(),se=se(residue),
                               z=residue.mean()/se(residue)))
        if pos==0:
            # Binary side channel C: P(C=S)=q. Marginalize C analytically per pair.
            for q in [.5,.6,.7,.8,.9,.95,1.]:
                plus,minus=pred(q),pred(1-q)
                w=np.where(label,q,1-q)
                loss=w*(y-plus)**2+(1-w)*(y-minus)**2
                est=paired(loss,n).mean(0)
                ref=base.mean()+4*q*(1-q)*price.mean()
                cue.append(dict(accuracy=q,mse=est.mean(),expected=ref,mcse=se(est),
                                ambiguity_remaining=4*q*(1-q),gain_pct=100*(1-ref/bv.mean())))
    low90,upper90=interval(mu,v,m2,v2,p)
    for m,l,u in [('mix50',low90,upper90),('open',b-1.644853627*np.sqrt(bv),b+1.644853627*np.sqrt(bv)),
                  ('old',mu-1.644853627*np.sqrt(v),mu+1.644853627*np.sqrt(v))]:
        c=paired((y>=l)&(y<=u),n)
        covers.append(dict(**d,method=m,mean=c.mean(),stay=c[0].mean(),flip=c[1].mean(),width=(u-l).mean()))
    return y,p,result

def lossall(y,p,result,panel,i):
    losses={k:(z-y)**2 for k,z in result.items()}
    if not NN:return losses
    for seed in (273,419,991):
        read=lambda name: np.load(WORK/f'{panel}_{name}_{seed}.npy',mmap_mode='r')[i]
        direct=read('direct')[:,:,0].T
        heads=read('two')
        plus,minus=heads[:,:,0].T,heads[:,:,1].T
        b=result['open']
        # The projected GRU uses the same nominal open-loop reference as the KF.
        for m,z in [('gru',direct),('gru_project',proj(b,plus,minus)),('gru_likelihood',p*plus+(1-p)*minus)]:
            losses.setdefault(m,np.zeros_like(y))
            losses[m]+=(z-y)**2/3
            seeds.append(dict(panel=panel,pos=POS[i],seed=seed,model=m,mse=((z-y)**2).mean()))
    return losses

def summarize(loss,panel,pos,collector):
    d=tag(panel,pos)
    n=loss['open'].shape[1]//2
    rec={k:paired(v,n) for k,v in loss.items()}
    for k,z in rec.items():
        a,b=z.mean(1)
        diff=(z-rec['open']).mean(0)
        # Unit of resampling: one paired trajectory, including all 96 times.
        avg=z.mean(0)
        factors=idx@np.vstack([avg,rec['open'].mean(0)]).T
        lo,hi=np.percentile(100*(1-factors[:,0]/factors[:,1]),[2.5,97.5])
        num=z-rec['open']
        bytime=loss[k].mean(1)
        stats.append(dict(**d,method=k,stay=a,flip=b,mse=(a+b)*.5,worst=max(a,b),
               worst_excess=max(num.mean(1)),gain=100*(1-z.mean()/rec['open'].mean()),low=lo,high=hi,
               prior90=.9*a+.1*b,prior10=.1*a+.9*b,
               end=bytime[-1],average_error=diff.mean(),mcse=se(diff)))
        for t,e in enumerate(bytime,1):time_rows.append(dict(**d,method=k,step=t,mse=e))
        collector.setdefault(f'{panel}_{k}',[]).append(z.astype('f'))
    for k,ref in [('protect_all','mix50'),('protect_10_90','mix50'),('mix50','independent'),
                  ('protect_all','independent'),('mix50','hard'),('mix50','old')]+([('gru','mix50'),('gru_project','gru'),('gru_likelihood','gru')] if NN else []):
        for name,w in [('equal',.5),('stay',1),('flip',0)]:
            a,b=[r[0]*w+r[1]*(1-w) for r in (rec[k],rec[ref])]
            f=idx@np.column_stack([a,b])
            lo,hi=np.percentile(100*(1-f[:,0]/f[:,1]),[2.5,97.5])
            ratios.append(dict(**d,group=name,method=k,reference=ref,gain=100*(1-a.mean()/b.mean()),low=lo,high=hi))

if __name__=='__main__':
    NN='--kf-only' not in __import__('sys').argv
    diag=[];stats=[];covers=[];time_rows=[];checks=[];cue=[];ratios=[];seeds=[]
    collector={}
    rng=np.random.default_rng(963215)
    idx=rng.multinomial(1024,np.full(1024,1/1024),size=2000).astype(float)
    for panel in ('nominal','shift'):
        dr=drivers(SEEDS[panel],1024,panel)
        with np.load(WORK/f'{panel}.npz') as f:
            yy=f['y']
        for i,pos in enumerate(POS):
            y,p,r=world(dr,pos,panel)
            np.testing.assert_array_equal(yy[i],y.T.astype('f'))
            loss=lossall(y,p,r,panel,i)
            summarize(loss,panel,pos,collector)
            print(panel,pos,*(f'{k}={l.mean():.4f}' for k,l in loss.items() if k in
                              ['open','old','mix50','independent','protect_all','oracle','gru']),flush=True)
    for name,data in [('metrics',stats),('diagnostics',diag),('coverage',covers),('time',time_rows),
                      ('identities',checks),('cue',cue),('comparisons',ratios),('seed',seeds)]:
        if data:write(name,data)
    np.savez_compressed(OUT/'paired_loss.npz',**{k:np.stack(v) for k,v in collector.items()})
    print('largest abs MC z',max(abs(r['z']) for r in checks),flush=True)
