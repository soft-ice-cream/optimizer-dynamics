"""Exact risk for fixed designs, evaluated with independent, untruncated estimates."""
from policies import *
from verify_bank import bank,se,BANK,B
from collections import defaultdict
def scores(x,g,r):
    i=BANK.index(r['policy']) if r['policy'] in BANK else 0
    _,h,l,k,_=x[i,0].T
    n,m=r['n'],r['m']
    z=r['lam'];b=r['beta']
    b2=g[i,0,0]
    if m==0:return l/n,b2
    if r['sector']==3:
        return l/n+z*z*P**2*x[i,3,:,4]/m,b2-2*P*z*g[i,0,3]+P**2*z*z*g[i,3,3]
    N=n+m
    var=(1-z)**2*l/N+2*z*(1-z)*k/N+z*z*(h/m+(b*b*l-2*b*k)*(1/m-1/N))
    return var,(1-z)**2*b2
def uncertainty(vec):
    # rows: independent or jointly paired pilots. Columns: independent bank full and LOO values.
    avg=vec.mean(0)
    err1=se(avg)
    err2=np.std(vec[:,0],ddof=1)/np.sqrt(len(vec)) if len(vec)>1 else 0.
    return avg[0],err1,err2,np.hypot(err1,err2)
def run(actual=False):
    schedule=plans(BANK,actual)
    results=[];delta=[];limits=[]
    for tag in CASES:
        x,g=bank(tag)
        a,d,ds,c=tariff()
        for i,name in enumerate(BANK):
            _,h,l,k,v=x[i,0,0]
            bb=g[i,0,0]
            if name=='avg':
                t,b=threshold(Moments(h,l,k,bb[0]),a,d)
                s,npb=threshold(frozen(tag),a,d)
                coeff=np.sqrt(a*l)*b
                pred=P*g[i,0,3,0]
                # Use a known target direction only as an independent mechanistic diagnostic.
                limits.append(dict(case=tag,h=h,l=l,k=k,B=bb[0],B_se=se(bb),scan_switch=s,ref_switch=t,N_switch=t/a,
                      target_S=P**2*g[i,3,3,0],target_D=pred,remaining=bb[0]-2*pred+P**2*g[i,3,3,0],
                      remaining_se=se(bb-2*P*g[i,0,3]+P**2*g[i,3,3]),fb=coeff,projected=h-k*k/l))
        for N in GRID_N:
            bag=defaultdict(list)
            for r in schedule:
                if r['case']==tag and r['size']==N:bag[r['policy']].append(r)
            byname={}
            for mode,rs in bag.items():
                v,b0=np.array([scores(x,g,r) for r in rs]).transpose(1,0,2)
                Rb=v+b0
                byname[mode]=Rb
                avg,e1,e2,e=uncertainty(Rb)
                def mean(k):return np.mean([z[k] for z in rs])
                results.append(dict(case=tag,size=N,seconds=budget(N),policy=mode,reps=len(rs),charge=mean('charge'),
                    n=mean('n'),m=mean('m'),lam=mean('lam'),zero=np.mean([z['lam']==0 for z in rs]),used=mean('used'),
                    V=v[:,0].mean(),bias2=b0[:,0].mean(),risk=avg,bank_se=e1,pilot_se=e2,se=e,
                    rel_avg=avg/byname['avg'][:,0].mean()))
            for ref in ['avg','band','d3','band3','frozen_full','paid','paid_focus']:
                for mode in byname:
                    if mode==ref:continue
                    # Independent streams for focus and global. Rep indices can be paired arbitrarily here.
                    v=byname[mode]-byname[ref]
                    z,s1,s2,s=uncertainty(v)
                    delta.append(dict(case=tag,size=N,ref=ref,policy=mode,change=z,bank_se=s1,pilot_se=s2,se=s,
                        lower=z-1.96*s,upper=z+1.96*s,rel=z/byname[ref][:,0].mean()))
    pre='elapsed_' if actual else ''
    save(pre+'risk',results);save(pre+'contrast',delta)
    if not actual:save('limits',limits)
def summary():
    for d in table('limits'):
        print(d['case'],'threshold sec',round(float(d['ref_switch']),2),'B/remaining',*[round(float(d[k])*1e6,2) for k in ('B','B_se','remaining','remaining_se')])
    for r in table('risk'):
        if r['policy'] in ('paid','paid_focus','frozen_full','paid_full','band','band3') and int(r['size'])>=131072:
            print(r['case'],r['size'],r['policy'],*[round(float(r[k]),3) for k in ('lam','zero','rel_avg')])
if __name__=='__main__':run();run(True);summary()
