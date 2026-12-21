"""Independent dense likelihood validation for all four averaging choices.
The Gaussian state is marginalized in one large covariance, without filtering.
"""
from graphchallenge_rawmix import *
from graphchallenge_tensor import evaluate
def component(f,obs,noise,cal,i,d,v,w,am,an):
    n,L=f.shape[:2];S=2*P
    nbr=pairs(n)[0][i]
    X=np.empty((L,n));H=np.empty((L,2))
    mat=np.zeros((2,n))
    cov=np.diag([.5,3.]);store=[]
    G=cal['gamma']*.5*(1.+d/cal['heat'])
    for t in range(L):
        r=f[i,t,0]
        phi=f[:,t,1]
        theta=phi+2.*np.pi*t/P
        H[t]=np.sqrt(2.)*np.array([np.cos(theta[i]),-r*np.sin(theta[i])])
        X[t]=-H[t]@mat
        X[t,0]+=obs[i,t]-H[t,0]*r
        store.append(cov.copy())
        for l in range(2):
            ang=theta+2.*np.pi*l/S
            g=np.array([np.sin(ang[i]),np.cos(ang[i])/r])
            if am:
                diff=phi[i]-phi[nbr]
                B=np.stack([np.sin(diff),np.cos(diff)/r])*.5
            else:B=np.outer(g,np.cos(ang[nbr]))
            mat[:,1:]+=B*f[nbr,t,0]*DT/S
            C=(np.diag([1.,1./r**2]) if an else 2.*np.outer(g,g))/S
            cov+=d*C+np.diag([0.,v/S])
            mat[:,0]-=G*r*C[:,0]
        mat[:,0]+=f[i,t,5:7]
    lags=np.arange(L)
    R=np.array(store)[np.minimum.outer(lags,lags)]
    V=np.einsum('ti,tsij,sj->ts',H,R,H)
    V+=P*noise[i]*np.eye(L)
    off=H[:,1]*lags/P
    V+=cal['dtune']*np.outer(off,off)
    q=-.5*X.T@np.linalg.solve(V,X)
    q[0,0]+=w-.5*np.linalg.slogdet(V)[1]
    return q
def check():
    rows=[]
    for b in (0,3):
        tr,y,t=observations(b,start=1885000000,ntr=64,ntest=8)
        y=y[:,:,:5];cal=calibration(tr)
        f,obs,noise=measurements(y[:1],blend=.15)
        for am in (False,True):
            for an in (False,True):
                F=tables(y,cal,average_force=am,average_noise=an)
                Q=np.stack([component(f[0],obs[0],noise[0],cal,2,d,v,w,am,an)for d,v,w in prior_grid(cal)])
                Q[:,0,0]-=logsumexp(Q[:,0,0])
                err=abs(Q-F[0,2]).max()
                grid=prior_grid(cal)
                mass=abs(1.-sum(np.exp(w)for d,v,w in grid))
                P0=np.array([2,1,4,0,3]);ix=np.triu_indices(5,1)
                base=fastbp(evaluate(F[:,:,None]),5)
                x=np.zeros((len(y),5,5));x[:,ix[0],ix[1]]=base
                expected=(x+x.swapaxes(1,2))[:,P0][:,:,P0][:,ix[0],ix[1]]
                changed=tables(y[:,P0],cal,average_force=am,average_noise=an)
                out=fastbp(evaluate(changed[:,:,None]),5)
                perm=abs(out-expected).max()
                assert err<1.e-8 and perm<1.e-9 and mass<1.e-12,(err,perm,mass)
                rows.append(dict(i=b,force=am,noise=an,dense=err,perm=perm,mass=mass))
    save('graphchallenge_rawcheck',rows)
    print('max dense',max(x['dense']for x in rows),'max permutation',max(x['perm']for x in rows))
if __name__=='__main__':check()
