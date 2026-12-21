"""Exploratory posterior mean risk relative to the known prior-mean predictor.

All quantities come from existing locked statistics. Subtract theta squared in
every held-out group to remove unrelated sampling variation in the prior risk.
"""
from orconfirm_report import *
def fieller(x,y,t):
    # Invert the two-sided t interval for E[y] - r E[x]. If x is not
    # significantly positive the ratio is not assigned a bounded interval.
    xx,xy,yy=np.cov(np.stack([x,y]))[np.triu_indices(2)]*(t*t/len(x))
    a=x.mean()**2-xx
    b=x.mean()*y.mean()-xy
    c=y.mean()**2-yy
    if a<=0. or x.mean()<=0.:return -np.inf,np.inf
    r=np.sqrt(max(0.,b*b-a*c))
    return (b-r)/a,(b+r)/a
def run():
    check_design()
    rows=[]
    means=[]
    ratios=[]
    for i,tau in enumerate(DURATIONS):
        for m in (1,2,3):
            v=[]
            for u in range(R):
                c=(m,i,u)
                s=base(c)+11000
                t=np.concatenate([np.random.default_rng(s+j).uniform(-AMP,AMP,BATCH)for j in range(NTEST//BATCH)])
                scores=res(c)
                gain=float((t*t).mean())-scores['stat'][:,3:]
                v.append(gain)
                for j,k in enumerate(ALL):
                    rows.append(dict(i=i,tau=tau,m=m,u=u,key=k,square=(t*t).mean(),**dict(zip(COL[3:],gain[j]))))
            v=np.stack(v)
            x=v[:,1,0]
            y=v[:,0,0]-x
            lo,hi=fieller(x,y,student.ppf(.975,R-1))
            cl,ch=fieller(x,y,student.ppf(1.-.025/12,R-1))
            ratios.append(dict(i=i,tau=tau,m=m,minimum_gain=x.mean(),reduced_gain=x.mean()+y.mean(),
                         change=y.mean(),increment=y.mean()/x.mean(),lo=lo,hi=hi,simul_lo=cl,simul_hi=ch,
                         risk_fraction=y.mean()/(AMP**2/3.-x.mean())))
            for j,k in enumerate(ALL):
                for h,metric in enumerate(COL[3:]):
                    change=v[:,j,h]
                    scale=AMP**2/3.
                    means.append(dict(i=i,tau=tau,m=m,key=k,metric=metric,prior=scale,risk=scale-change.mean(),
                                      prior_fraction=change.mean()/scale,**tests(change)))
    holm(means)
    holm(means,'sign','holm_sign')
    save('orconfirm_anchor_runs',rows)
    save('orconfirm_anchor',means)
    save('orconfirm_anchor_ratios',ratios)
    for metric in COL[3:]:
        for k in ALL:
            selected=[z for z in means if z['key']==k and z['metric']==metric]
            print(metric,k,'gain-loss',*[sum(z['holm']<.05 and z['delta']*sg>0 for z in selected)for sg in (1,-1)],
                  'short',*[round(z['delta']*1.e6,3)for z in selected if z['i']==0])
if __name__=='__main__':run()
