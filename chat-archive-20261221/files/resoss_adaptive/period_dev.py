"""Pilot power/variance and supervised contrasts for 1:m resonance labels."""
from period_core import *
import period_readout as pr
from scipy.stats import rankdata
THETA=.25
def newdata(n,K,m,seed,theta=THETA,labels=True,alt=True,global_fit=False):
    bags=[]
    for j in range(0,n,256):
        d=draws(min(256,n-j),K,m,seed+j//256)
        rec={}
        if labels:
            y,s,v=physical(d,m)
            a,h,D=averaged(d,m)
            rec.update(y=y,values=s,avg=a,bar=h)
            if global_fit:
                import period_global as pg
                rec['global1']=pg.labels(d,m)
        else:rec.update(y=physical(d,m,theta=0.)[0])
        if alt:
            rec.update(p=physical(d,m,theta=theta)[0],n=physical(d,m,theta=-theta)[0])
        bags.append(rec)
    out={k:np.concatenate([a[k] for a in bags])for k in bags[0]}
    for key in ('y','p','n','avg'):
        if key in out:
            out[key]=pr.features(out[key],m)
    return out
def linear_suite(data,order,theta=THETA,arch='ridge',ridge=.03,adjust=False):
    z=data['y']
    cfg,F,A=pr.linear_context(z,order,arch,ridge=ridge)
    ref=z['analytic'][:,order-1] if adjust else 0.
    ret={}
    def fit_one(target):
        return dict(cfg,output=np.linalg.solve(A,F.T@(target-ref)/len(F)),adjust=int(adjust))
    for k,key in enumerate(NAMES):
        if key=='sensor' and order==2:continue
        ret[key]=fit_one(data['values'][:,k,order-1])
    if 'global1'in data and order==1:ret['global1']=fit_one(data['global1'])
    if 'p' in data:
        pos=pr.fixed_map(data['p'],cfg,order,arch)
        neg=pr.fixed_map(data['n'],cfg,order,arch)
        paired=(pos-neg)/(2*theta) if order==1 else (pos+neg-2*F)/theta**2
        def change(B):
            rhs=B.mean(0)
            if adjust:rhs-=F.T@ref/len(F)
            return dict(cfg,output=np.linalg.solve(A,rhs),adjust=int(adjust))
        ret['paired']=change(paired)
        n=len(pos)//3
        # Three independent branches, same total number of simulator calls as the full pool of singles.
        iid=(pos[:n]-neg[n:2*n])/(2*theta) if order==1 else (pos[:n]+neg[n:2*n]-2*F[2*n:3*n])/theta**2
        ret['independent']=change(iid)
        ret['paired_third']=change(paired[:n])
    if 'avg' in data:
        a=data['bar'][:,order-1]
        if adjust:a=a-data['avg']['analytic'][:,order-1]
        ret['average']=dict(pr.model(data['avg'],a,order,arch=arch,ridge=ridge),adjust=int(adjust))
    return ret
def evaluate_linear(x,models):
    return {k:pr.estimate(x,c)+(x['analytic'][:,int(c['order'])-1] if int(c['adjust']) else 0.)
            for k,c in models.items()}
def assess(scores,theta=THETA):
    p,f,n=scores
    mu=np.mean(f);v=f.var()
    a=np.mean(p-n)/(2*theta)
    b=np.mean(p+n-2*f)/theta**2
    return dict(sd=np.sqrt(v),d1=a/np.sqrt(v),d2=b/np.sqrt(v),shift=.5*np.mean(p+n-2*f)/np.sqrt(v))
def study():
    out=[]
    for m in range(1,4):
        s=1420000000+m*100000
        test=newdata(16384,12,m,s+5000,labels=False)
        train=newdata(2048,12,m,s,global_fit=True)
        print('m',m,flush=True)
        for order in (1,2):
            for a in (0,1):
                for arch in ('ridge','mix'):
                    z=linear_suite(train,order,arch=arch,adjust=a)
                    vs=[]
                    for key in ('p','y','n'):
                        x=test[key]
                        v=evaluate_linear(x,z)
                        for k in ('analytic','radial'):v[k]=x[k][:,order-1]
                        vs.append(v)
                    r={}
                    for k in vs[0]:
                        h=assess([v[k]for v in vs])
                        out.append(dict(m=m,order=order,arch=arch,adjust=a,label=k,**h))
                        r[k]=round(float(h['d1']*.25 if order==1 else h['shift']),4)
                    print(order,a,arch,r,flush=True)
                    save('period_dev',out)
if __name__=='__main__':study()
