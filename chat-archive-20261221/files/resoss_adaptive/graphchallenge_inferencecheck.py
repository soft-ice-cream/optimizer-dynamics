"""Inspect finite-iteration error against exact enumeration on small graphs.
Also verify the derivative and conditional differences entering residual fitting.
"""
from graphchallenge_rawlearn import *
from graphchallenge_tensor import factors
from scipy.special import expit
def exact(E):
    b,n,z=E.shape
    if n>5:raise ValueError('Exhaustive checks restricted to very small graphs')
    i,j=np.triu_indices(n,1)
    g=((np.arange(1<<len(i))[:,None]>>np.arange(len(i)))%2).astype(int)
    A=np.zeros((len(g),n,n),int);A[:,i,j]=g;A+=A.swapaxes(-1,-2)
    nbr=pairs(n)[0]
    idx=A[:,np.arange(n)[:,None],nbr]@(1<<np.arange(n-1))
    V=np.stack([E[:,q,idx[:,q]]for q in range(n)]).sum(0)
    return np.column_stack([logsumexp(V[:,a==1],axis=1)-logsumexp(V[:,a==0],axis=1)for a in g.T])
def derivatives(y,cal,seed):
    F=tables(y,cal)[:,:,None]
    F0=evaluate(F)
    H=terms(F)
    step=1.e-5
    fd=(evaluate(F,1.+step)-evaluate(F,1.-step))/(2.*step)
    ed=abs(fd-H[...,1]).max()
    ev=abs(F0-H[...,0]).max()
    n=y.shape[1]
    A=phy.bernoulli(len(y),n,seed)
    D=diffs(H,A)
    nbr=pairs(n)[0]
    def value(a):
        ids=a[:,np.arange(n)[:,None],nbr].astype(int)@(1<<np.arange(n-1))
        return H[np.arange(len(a))[:,None],np.arange(n),ids].sum(1)
    worst=0.
    for i,j in zip(*np.triu_indices(n,1)):
        ap=A.copy();am=A.copy()
        ap[:,i,j]=ap[:,j,i]=1.
        am[:,i,j]=am[:,j,i]=0.
        worst=max(worst,abs(value(ap)-value(am)-D[:,i,j-1]-D[:,j,i]).max())
    assert max(ev,worst)<1.e-9 and ed<1.e-6,(ev,ed,worst)
    return dict(value=ev,derivative=ed,conditional=worst)
def run():
    check=[];rows=[]
    for i in range(4):
        tr,y,t=observations(i,start=1885300000,ntr=1024,ntest=1024)
        cal=calibration(tr)
        check.append(dict(i=i,**derivatives(y[:16],cal,1885650000+i)))
        for key in ('frame','raw'):
            x=[];p=[]
            for start in range(0,len(y),96):
                obs=y[start:start+96]
                F=tables(obs,cal)[:,:,None]if key=='raw'else factors(obs,cal)
                E=evaluate(F)
                p.append(fastbp(E,y.shape[1]));x.append(exact(E))
            p=np.concatenate(p);x=np.concatenate(x)
            ep=abs(expit(p)-expit(x))
            d=(np.logaddexp(0.,p*(1.-2.*t))-np.logaddexp(0.,x*(1.-2.*t))).mean(1)
            m,l,h=ci(d)
            rows.append(dict(i=i,key=key,bp=metric(t,p)['loss'],exact=metric(t,x)['loss'],
                             delta=m,lo=l,hi=h,mae=ep.mean(),p95=np.quantile(ep,.95),p99=np.quantile(ep,.99),worst=ep.max()))
            print(i,key,[round(float(v),7)for v in (m,l,h,ep.mean(),ep.max())],flush=True)
    save('graphchallenge_inference',rows);save('graphchallenge_derivatives',check)
if __name__=='__main__':run()
