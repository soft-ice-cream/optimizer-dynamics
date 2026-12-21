"""Compare label noise using independent replicas at the same conditions."""
from coframe_proxy import *
def stat(y,m0,L):
    w=whiten(L,m0,y)
    return w,outer(w,w)
def difference(y,c):
    return tuple(a-b for a,b in zip(y,c))
def bundle(z,t,d,seed,quick=False):
    inputs=[prepare(z,t,d),prepare(z,t,d,kind=0),prepare(z,t,d,linear=False)]
    m,r=predict(inputs[0],d)
    cov=r-outer(m,m)
    L=np.linalg.cholesky(cov+.002*np.eye(4))
    outs=[];extra=[]
    for i in range(2):
        e,c=draws(len(t),d,seed+i)
        q=physical(z,t,e,c,d)
        g=inputs[0]
        y=stack(q['end'])
        a=stat(y,m,L)
        lab=laboratory(q,g,d)[0]
        val=dict(hard=a)
        for k,proxy in [
          ('res',measured(q,g,d)),('static',measured(q,g,d,'static')),
          ('start',measured(q,g,d,'start')),('lab',lab),
          ('zero',measured(q,inputs[1],d)),('nojac',measured(q,inputs[2],d)),
          ('clock',stack(g['pos'][:,-1]*phasor(q['phi'][:,-1,None]*d.freq)))]:
            val[k]=difference(a,stat(proxy,m,L))
        if not quick:
            h=physical(z,t,-e,-c,d)
            b=stat(stack(h['end']),m,L)
            mb=measured(h,g,d)
            delta=difference(b,stat(mb,m,L))
            val['anti']=tuple((v+w)*.5 for v,w in zip(a,b))
            val['res_anti']=tuple((v+w)*.5 for v,w in zip(val['res'],delta))
        outs.append(val)
        extra.append(q['peak'])
    rows=[]
    for k in outs[0]:
        x,y=outs[0][k];u,v=outs[1][k]
        dm=.5*((x-u)**2).sum(1)
        ds=.5*((y-v)**2).sum((1,2))
        # Unbiased squared signal relative to the proxy moment for 'res'.
        rows.append(dict(key=k,m=d.m,K=d.K,nu=d.nu,tau=d.tau,heat=d.heat,n=len(z),
               mean=dm.mean(),second=ds.mean(),p99=np.quantile(dm+ds,.99),
               targetM=(x*u).sum(1).mean(),targetS=(y*v).sum((1,2)).mean(),peak=max(a.max()for a in extra),
               sat=np.mean(np.concatenate(extra)>4.)))
    return rows
def specs(m):
    for nu in (0.,.5,1.,1.5):
        for tau in (.12,.48,.96):
            for heat in (.3,1.):
                yield Spec(m=m,nu=nu,tau=tau,heat=heat)
    for K in (3,6,12,24,48,96):
        for heat in (0.,.2,.5,1.):
            yield Spec(m=m,K=K,heat=heat)
def run(m,n=3072):
    rows=[];start=time.perf_counter()
    for i,d in enumerate(specs(m)):
        s=3601000000+m*400000+i*1000
        z,t=conditions(n,s)
        out=bundle(z,t,d,s+10)
        rows+=out
        save(f'coframe_dev_{m}',rows)
        print(m,i,d.K,round(time.perf_counter()-start,2),*[round(v['second'],5) for v in out[:6]],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
