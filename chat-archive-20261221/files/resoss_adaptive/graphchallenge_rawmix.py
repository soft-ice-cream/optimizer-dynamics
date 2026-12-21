"""Mixture of within-frame linear Gaussian innovation filters.
Only empirical calibration from the free pool enters likelihoods.
"""
from graphchallenge_raw import *
def prior_grid(cal):
    # Compress the seven-point distribution to three groups by conditional means.
    q={}
    for key in ('a','r'):
        prior=[]
        for lo,hi in [(0,2),(2,4),(4,7)]:
            w=cal[key+'_mix'][lo:hi]
            mass=w.sum()
            val=w@cal[key+'_grid'][lo:hi]/mass
            prior.append((val,mass))
        q[key]=prior
    return [(d,v,np.log(w*a))for d,w in q['r'] for v,a in q['a']]
def tables(y,cal,*,blend=.15,high=.0,ito=0.,average_force=False,average_noise=False):
    z=measurements(y,blend=blend,high=high)
    n=y.shape[1]
    vals=[]
    for d,v,w in prior_grid(cal):
        G,L=row(z,cal,d,v,damp=.5,amp=1.,ito=ito,average_force=average_force,average_noise=average_noise)
        Q=-.5*G
        Q[...,0,0]+=w-.5*L
        vals.append(Q)
    F=np.stack(vals,axis=2)
    F[...,0,0]-=logsumexp(F[...,0,0],axis=2,keepdims=True)
    return F
def combine(F,gain=1.,temperature=1.):
    n=F.shape[1]
    bits=np.column_stack([np.ones(1<<(n-1)),gain*pairs(n)[2]])
    u=np.einsum('...ij,lj,li->...l',F,bits,bits,optimize=True)
    return fastbp(temperature*logsumexp(u,axis=2),n)
def dev():
    rows=[]
    for i in (1,3,2,0):
        tr,y,t=observations(i,start=1882100000,ntr=640,ntest=768)
        cal=calibration(tr)
        p=apply(y,lambda x:predict(x,cal,atten=.94),batch=96)
        rows.append(dict(i=i,model='frame',ito=0.,scale=.94,temp=1.,**metric(t,p)))
        print(i,'frame',round(float(rows[-1]['loss']),6))
        for ito in (0.,1.):
            tic=time.perf_counter()
            F=np.concatenate([tables(y[j:j+96],cal,ito=ito)for j in range(0,len(y),96)])
            for gain in (1.,.97,.94,.91):
                for temp in (1.,.92):
                    p=combine(F,gain,temp)
                    rows.append(dict(i=i,model='raw',ito=ito,scale=gain,temp=temp,**metric(t,p)))
            print(i,ito,round(time.perf_counter()-tic,3),[round(float(r['loss']),6)for r in rows[-8:]],flush=True)
        save('graphchallenge_rawmix_dev',rows)
if __name__=='__main__':dev()
