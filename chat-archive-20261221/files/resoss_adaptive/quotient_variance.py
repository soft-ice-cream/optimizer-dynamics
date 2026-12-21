"""Independent conditional variance and reference-score checks of the projection."""
from quotient_score import *
def reduced(a,g,z,t,d,s):
    e,c=draws(len(z),d,s)
    q=physical(z,t,e,c,d)
    x,y,v,r=values(a,g,d,q,c)
    x=x-a['offset']
    L,N=micro.corrected(x,r,z,t,e,c,q,d,a)
    return dict(raw=moments(x),full=correction(x,y),ref=moments(y),micro=L,microphase=N,
       angle=q['phi'][:,-1],end=stack(q['end']),peak=q['peak'],
       mixed=thermal_adjust(x,v,r,a)-vector(0.*x,cross(v,r)),thermal=thermal_adjust(x,v,r,a))
def alternatives(a,g,z,t,d,s,meshfactor=1):
    k=reduced(a,g,z,t,d,s)
    size=max(1024,int(np.ceil(128*d.nu*d.m/d.heat)))*meshfactor
    p=points(a,k['end'],d,size,8.,32)
    w=projection_terms(k,p,d)
    P=projection(p['tng'])
    w['forced']=w['score']-project(k['raw']-k['microphase'],P)
    w['total']=k['raw']
    w['clock']=k['raw']-k['micro']
    return w,k['peak']
def specs(m):
    for i in (0,2,6,7,8,11,12):
        yield 'dev'+str(i),design(m,i)
    for k in (4,8,16,32,64):
        h=np.sqrt(2./k)
        yield f'local{k}',Spec(m=m,K=k,tau=.48,heat=h,nu=1.)
    for nu in (0.,.02,.05,.10,.2,.5):
        yield f'small{nu}',Spec(m=m,K=8,tau=.48,heat=.25,nu=nu)
def pair(d,seed,count=2048,batch=128):
    z,t=conditions(count,seed)
    out=[];peak=[]
    for j in range(0,count,batch):
        sl=slice(j,j+batch)
        g,a=input_data(z[sl],t[sl],d)
        val=[]
        for r in range(2):
            x,u=alternatives(a,g,z[sl],t[sl],d,seed+100+2*j+r)
            val.append(x)
            peak.append(u)
        out.append({k:np.stack([v[k]for v in val]) for k in val[0]})
    rows=[]
    ref=np.concatenate([a['score']for a in out],1)
    for key in out[0]:
        x,y=np.concatenate([a[key]for a in out],1)
        q=.5*inner(x-y,x-y)
        a=.5*inner(x[:,:4]-y[:,:4],x[:,:4]-y[:,:4])
        b=inner(x,y)
        delta=.5*(x+y-ref[0]-ref[1])
        r=.5*inner(ref[0]-ref[1],ref[0]-ref[1])
        # A diagnostic of the mean shift for the controls. 'joint' and
        # 'normal' deliberately target other quantities.
        se=delta.std(0,ddof=1)/np.sqrt(len(delta))
        zscore=abs(delta.mean(0))/np.maximum(se,1.e-12)
        rows.append(dict(m=d.m,K=d.K,tau=d.tau,nu=d.nu,heat=d.heat,key=key,n=count,
            variance=q.mean(),first=a.mean(),second=q.mean()-a.mean(),signal=b.mean(),
            ratio=q.mean()/r.mean(),p99=np.quantile(q,.99),change=(q-r).mean(),
            change_se=(q-r).std(ddof=1)/np.sqrt(len(r)),max_z=zscore.max(),peak=np.max(peak),sat=(np.concatenate(peak)>4.).mean()))
    return rows
def run(m,count=2048):
    rows=[];tick=time.perf_counter()
    for j,(kind,d)in enumerate(specs(m)):
        s=3690000000+500000*m+10000*j
        r=pair(d,s,count)
        rows.extend(dict(design=kind,**v)for v in r)
        save(f'quotient_variance_{m}',rows)
        vals={u['key']:u for u in r}
        print(m,kind,round(time.perf_counter()-tick,2),*['%.4g'%vals[k]['variance']for k in
             ('score','along_microphase','project_full','project_microphase','forced')],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
