"""Supplementary variance-rate experiment at fixed K*tau.

Only fixed-strength estimators are used here. The cost-normalized ordinate
is a *moment* variance, not a test error or a trained model's accuracy.
"""
from common import np, save, table, ROOT, sys, time
from gramaudit_cost import pair_controls, physical
from gramaudit_bias import coefficient
from gramaudit_aug import correction, pooled_scale, nonlinear_rank, Static, D0, law, mirrored
from period_core import draws

SEED=3188600000
N=3072
DESIGN=tuple((m,K,la)for la in (.1,1.,.0003)for m in (1,3)
             for K in (48,96,192,384,768,1536,3072))+tuple(
             (2,K,.0003)for K in (48,96,192,384,768,1536,3072))
NAMES=('uncorrected','single','single_full','pair','pair_full')


def block(m,K,la,key,n):
    d=draws(n,K,m,key)
    t=np.random.default_rng(key+1).uniform(-1.,1.,n)
    model=Static(d,m,la)
    q=la*(2.*D0+(d[5]*abs(model.x))**2)/(6.*K**2)
    ca,cb=nonlinear_rank(model,d[6],q,pooled_scale(d))
    S,T=physical(d,m,K,la,t)
    N,H=physical(mirrored(d),m,K,la,t)
    A,X,W,R=correction(d,m,la,t)
    _,Y,_,Z=pair_controls(d,m,la,t)
    P,L=S-A-X,T-W-R
    E,U=.5*(S+N)-A-Y,.5*(T+H)-W-Z
    return dict(uncorrected=(S,T),single=(P,L),single_full=(P-ca,L-cb),
                pair=(E,U),pair_full=(E-ca,U-cb))


def blocks(i,m,K,la,n=N):
    key=SEED+i*8000
    size=min(256,max(1,16384//K))
    assert key+3*((n+size-1)//size)<key+8000 and key+8000<3189000000
    q=[block(m,K,la,key+3*j,min(n-low,size))for j,low in enumerate(range(0,n,size))]
    M,B=law(K,m,la)
    h,U=np.linalg.eigh(M)
    G=(U/np.sqrt(h))@U.T
    v=np.linalg.solve(M,B)
    R=v@B
    expected=coefficient(m)[1]
    rows=[]
    for name in NAMES:
        cost=2 if name.startswith('pair') else 1
        A,T=(np.concatenate(a)for a in zip(*[x[name]for x in q]))
        d=(T-A@v)@G/np.sqrt(R)
        gram=(G@A@G).reshape(n,-1)
        rhs=T@G/np.sqrt(R)
        row=dict(i=i,m=m,K=K,la=la,method=name,seed=key,n=n,cost=cost,R=R)
        offset=K*(A@v-T)[:,0]
        row.update(offset=offset.mean(),offset_se=offset.std(ddof=1)/np.sqrt(n),
                   weak_limit=expected,offset_ratio=offset.mean()/expected)
        for label,x in (('score',d),('gram',gram),('rhs',rhs)):
            # Sample covariance trace. Influence standard errors are descriptive.
            v0=x-x.mean(0)
            h=np.einsum('ni,ni->n',v0,v0)*cost*n/(n-1)
            row[label]=h.mean()
            row[label+'_se']=h.std(ddof=1)/np.sqrt(n)
            row[label+'_max']=h.max()/h.sum()
        a=d.sum(0)
        delta=(a@a-np.sum(d*d))/(n*(n-1))
        leave=np.sum((a-d)**2,axis=1)-np.sum(d*d)+np.sum(d*d,axis=1)
        leave=leave/((n-1)*(n-2))
        assert abs(leave.mean()-delta)<1.e-8*(1.+abs(delta))
        row['bias2']=delta
        row['jackknife']=np.sqrt((n-1)*np.mean((leave-leave.mean())**2))
        rows.append(row)
    return rows


def main():
    name='gramaudit_rate'
    existing=table(name)if(ROOT/(name+'.csv')).exists()else []
    done={int(r['i'])for r in existing}
    assert len(done)*len(NAMES)==len(existing)
    start=time.perf_counter()
    for i,(m,K,la)in enumerate(DESIGN):
        if i in done:continue
        new=blocks(i,m,K,la)
        existing+=new
        save(name,existing)
        print(i,m,K,la,'ratio',round(new[-1]['score']/new[1]['score'],4),
              'time',round(time.perf_counter()-start,1),flush=True)
    values=table(name)
    result=[]
    for m in (1,2,3):
        for la in (.1,1.,.0003):
            if m==2 and la!=.0003: continue
            for method in NAMES:
                rows=[r for r in values if int(r['m'])==m and float(r['la'])==la
                      and r['method']==method and int(r['K'])>=384]
                assert len(rows)==4
                k=np.array([float(r['K']) for r in rows])
                item=dict(m=m,la=la,method=method,Kmin=k.min(),Kmax=k.max())
                for label in ('score','gram','rhs'):
                    y=np.array([float(r[label])for r in rows])
                    item[label+'_slope']=np.polyfit(np.log(k),np.log(y),1)[0]
                    item[label+'_relative_se']=np.max([float(r[label+'_se'])/float(r[label])for r in rows])
                    item[label+'_max']=np.max([float(r[label+'_max'])for r in rows])
                result.append(item)
    save('gramaudit_rate_power',result)


if __name__=='__main__':main()
