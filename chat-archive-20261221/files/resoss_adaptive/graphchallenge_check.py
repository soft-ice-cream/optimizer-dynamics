"""Independent dense, brute-force and equivariance checks of the classical challengers."""
from graphchallenge_raw import *
from scipy.linalg import block_diag
def direct_check(y,cal,cfg):
    g=observations_geom(y)
    n=y.shape[1]
    rx=g['r'][0]
    K=rx.shape[1]
    N=np.eye(K,k=-1)+np.eye(K,k=1);I=np.eye(K)
    W=(2.*I/3.+N/6.)
    M=2.*I-N
    A=np.exp(1j*g['phase'][0])*rx
    E=[]
    for i in range(n):
        r=rx[i]
        U=.03j*A[pairs(n)[0][i]]*np.exp(-1j*g['phase'][0,i])
        noise=g['noise'][0,i]
        ll=[]
        for a in pairs(n)[2]:
            f=(a@U)*cfg['atten']
            comps=[]
            for kind in ('r','a'):
                terms=[]
                for pi,v in zip(cal[kind+'_mix'],cal[kind+'_grid']):
                    if kind=='r':
                        Q=W*v+noise*M
                        gamma=cal['gamma']*(1.+cfg['damp']*(v/cal['heat']-1.))
                        e=g['dr'][0,i]+gamma*r-.5*cfg['ito']*v/r-f.real
                    else:
                        w=np.diag(np.sqrt(cal['heat']+v*r**2))
                        Q=w@W@w+noise*M+cal['dtune']*np.outer(r,r)
                        e=g['da'][0,i]*r-f.imag
                    terms.append(np.log(pi)-.5*np.linalg.slogdet(Q)[1]-.5*(e@np.linalg.solve(Q,e)))
                comps.append(logsumexp(terms))
            ll.append(sum(comps))
        E.append(np.array(ll)-ll[0])
    return np.array(E)
def raw_check(y,cal):
    """Build the entire covariance of all sample observations by literal microsteps."""
    z,obs,noise=measurements(y)
    b,n,L=obs.shape
    dur=np.arange(L)/P
    tr=cal['dtune'];d=cal['heat'];G=cal['gamma'];w=cal['spin']
    S=2*P
    ns,_,bits=pairs(n)
    E=[]
    for i in range(n):
        f=np.zeros(2);C=np.diag([.5,3.])
        mu=[];cum=[];rows=[];g=np.zeros((2,n-1))
        for t in range(L):
            r=z[0,i,t,0]
            q=z[0,:,t,1]+2.*np.pi*t/P
            h=np.sqrt(2.)*np.array([np.cos(q[i]),-r*np.sin(q[i])])
            rows.append(h)
            cum.append(C.copy())
            mu.append(np.r_[obs[0,i,t]-h[0]*r-h@f,-h@g])
            for j in range(2):
                phase=q+j*2.*np.pi/S
                u=np.sin(phase[i]);v=np.cos(phase[i])
                a=np.array([u,v/r])
                C+=2.*d/S*np.outer(a,a)+np.diag([0.,w/S])
                f+=np.array([-2.*G*r*u*u+d*v*v/r,-2.*(G+d/r**2)*u*v])/S
                g+=DT/S*np.outer(a,(z[0,:,t,0]*np.cos(phase))[ns[i]])
            f+=z[0,i,t,5:7]
        H=np.array(rows);B=np.array(cum);X=np.array(mu)
        V=np.einsum('ti,tsij,sj->ts',H,B[np.minimum.outer(np.arange(L),np.arange(L))],H)
        V+=tr*np.outer(H[:,1]*dur,H[:,1]*dur)+np.eye(L)*P*noise[0,i]
        Z=X.T@np.linalg.solve(V,X)
        a=np.column_stack([np.ones(len(bits)),bits])
        e=-.5*((a@Z*a).sum(1)+np.linalg.slogdet(V)[1])
        E.append(e)
    return np.array(E)
def run():
    rows=[]
    for i in (0,1,2,3):
        tr,y,target=observations(i,start=1881600000,ntr=64,ntest=8)
        c=calibration(tr,atten=.94)
        actual=potential(y[:1],c)[0]
        analytic=direct_check(y[:1],c,c['cfg'])
        gap=abs(actual-analytic).max()
        assert gap<2.e-8
        z=measurements(y[:1])
        rawmat=direct(z,c,c['heat'],c['spin'])[0]
        rawref=raw_check(y[:1],c)
        gap2=abs(rawmat-rawref).max()
        assert gap2<1.e-5
        gen=np.random.default_rng(1881900000+i)
        p=gen.permutation(y.shape[1]);n=len(p)
        a=predict(y,c);b=predict(y[:,p],c)
        x=np.zeros((len(y),n,n));ix=np.triu_indices(n,1)
        x[:,ix[0],ix[1]]=a
        expected=(x+x.swapaxes(1,2))[:,p][:,:,p][:,ix[0],ix[1]]
        gap3=abs(expected-b).max()
        assert gap3<5.e-9
        t=c['r_mix'].sum();u=c['a_mix'].sum()
        assert max(abs(t-1.),abs(u-1.))<1.e-12
        rows.append(dict(i=i,dense=gap,kalman=gap2,perm=gap3))
        print(rows[-1])
    save('graphchallenge_algebra',rows)
if __name__=='__main__':run()
