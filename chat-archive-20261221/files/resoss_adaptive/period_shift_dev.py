"""Small development study of Brownian directions for translated scores."""
from period_shift import *
from period_variance import tensor,channels,summaries
import period_global_second as pg
def once(n,m,K,seed,g,variants):
    bags=[]
    for j in range(0,n,256):
        d=draws(min(n-j,256),K,m,seed+j//256)
        y,s,_=physical(d,m)
        base=pg.from_observations(d,m,y)if g else s[:,5]
        x=starts(d,m)
        states={'center':y,'lagged':lagged(d,y),'half':.5*(y+np.concatenate([x[:,0:1],y[:,:-1]],axis=1))}if g else {'start':x[:,:-1],'center':y,'middle':.5*(x[:,1:]+x[:,:-1])}
        a={'path':s[:,0],'hybrid':s[:,5],'base':base,'clock':mask(d),'ratio':effective(d,m)}
        for k,z in states.items():
            if not variants and k not in ('start','center'):continue
            parts=global_parts(d,m,y,z=z)if g else block_parts(d,m,z=z)
            for rate in ([.5,1.]if variants else [1.]):
                a[k+str(rate)]=combine(base,*parts,scale=rate)
        bags.append(a)
    return {k:np.concatenate([b[k]for b in bags]) for k in bags[0]}
def dev(g=False):
    out=[]
    for m in (1,2,3):
        for K in [12,48]:
            t=time.perf_counter()
            bag=once(4096 if K==12 else 1024,m,K,1482000000+100000*m+100*K,g,True)
            for h in (-1,0,1):
                keep=(bag['clock']==h) if h>=0 else np.ones(len(bag['clock']),bool)
                for key,v in bag.items():
                    if key in ('clock','ratio'):continue
                    a=v[keep]
                    r=bag['ratio'][keep].mean(0)
                    out.append(dict(m=m,K=K,shared=h,key=key,n=len(a),mean1=a[:,0].mean(),mean2=a[:,1].mean(),
                         variance1=a[:,0].var(ddof=1),variance2=a[:,1].var(ddof=1),eff=r[1],avg=r[0]))
            print(m,K,round(time.perf_counter()-t,2),[(r['key'],round(r['variance1'],3),round(r['variance2'],3))for r in out if r['m']==m and r['shared']==-1 and r['K']==K],flush=True)
            save('period_shift_dev_'+('global'if g else 'block'),out)
if __name__=='__main__':dev('--global'in sys.argv)
