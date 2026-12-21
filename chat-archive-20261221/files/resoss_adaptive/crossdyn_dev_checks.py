"""Rebuild auxiliary development curves from the pilot caches only."""
from crossdyn_plan import *
import crossdyn_quadrature as cq
import crossdyn_analytic as ca

def run():
    quadrature=[];integral=[]
    for law,u in cases(True):
        d=load(path(CACHE,law,u,True))
        ev=d['test']
        for orders,n in [((2,2,3,3),8192),((3,3,4,4),1024)]:
            start=time.perf_counter()
            scores=cq.assess(ev['obs'][:n],ev['theta'][:n],law,cq.grid(orders))
            if n==8192:
                baseline=scores
                error=0.
            else:error=(scores[:,0]-baseline[:n,0]).mean()
            quadrature.append(dict(law=law,u=u,grid=int(np.prod(orders)),n=n,
                                   gain=scores[:,0].mean(),coverage=np.mean(abs(scores[:,1]-.5)<=.45),
                                   seconds=time.perf_counter()-start,error=error))
        tr=select(d['train'],N)
        ref=ca.integrated(tr,None)
        for key in ('path','force','dynamic','reduced','joint','trial_joint'):
            a=ca.integrated(tr,key)
            b=ca.integrated(tr,key,nodes=128)
            c=ca.target(tr,key+'/weak')
            row=dict(law=law,u=u,key=key,raw=(ref**2).sum(1).mean(),integral=(a*a).sum(1).mean(),
                     sampled=(c*c).sum(1).mean(),diff=(abs(a-c)**2).sum(1).mean(),
                     latent=abs(ref-a).max(),error=abs(a-b).max())
            if key=='path':assert row['latent']<1.e-8
            assert row['error']<1.e-8
            integral.append(row)
    for name,rows in [('quadrature',quadrature),('integral',integral)]:
        title='crossdyn_'+name+'_pilot'
        if (ROOT/(title+'.csv')).exists():
            old=table(title)
            assert len(old)==len(rows)
            for a,b in zip(rows,old):
                for k,v in a.items():
                    if isinstance(v,str):assert v==b[k]
                    elif k!='seconds':assert abs(float(v)-float(b[k]))<1.e-10
        else:save(title,rows)
        print('Verified',title,len(rows),flush=True)
if __name__=='__main__':run()
