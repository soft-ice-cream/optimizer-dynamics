"""Brute-force conditioning checks for the two-dimensional quadrature."""
from rotorx_condition_finite import *
def verify(m,h,dt,rng):
    n=3;N=29
    x=rng.normal(size=(n,4,H,2))+1j*rng.normal(size=(n,4,H,2))
    o=rng.normal(size=(n,3,1,2))+1j*rng.normal(size=(n,3,1,2))
    X,Y,u=fields(x,o,m,N,'ridge')
    z=integrate(X,Y,u[:,:,0,0],u[:,:,0,1],h,dt)
    norm,peers,amps=check(x,o[:,:,0],m,h)
    g=temporal(h,dt);b=H-1+h
    sweep=2.*np.pi*np.arange(N)/N
    omega=char(sweep[:,None]*I)
    t=h*dt/.2
    q=.001*t;jitter=.004;slope=.001*t*t/4.
    a,prob=angles([q,jitter],m,z['extent'][0],1)
    r,s=angles([slope],m,z['extent'][0],1)
    rows=[]
    for j in range(n):
        def direct(arm,mult):
            y=norm[j,:,:,arm].T[None]*omega.conj()[:,:,None]**mult
            v=peers[j,:,arm][None]*char(-mult*sweep[:,None]*b)
            p=posterior(y,v,g,penalty=1.)
            cov=p['spatial']
            logmass=-H*np.linalg.slogdet(cov)[1]-np.linalg.slogdet(cov[:,1:,1:])[1]
            return p,logmass
        U,L=direct(0,1);V,M=direct(1,m)
        def prediction(phase,weights,key):
            keep=weights>0.
            phase=phase[:,keep];weights=weights[keep]
            raw=phase**m
            y,scale,lp=condition(V,raw)
            y*=char(sweep[:,None]*b*m)
            if key=='band':
                lx=condition(U,np.ones((1,1)))[2]
            elif key=='reverse':lx=condition(U,phase.conj())[2]
            else:lx=condition(U,phase)[2]
            if key=='independent':
                # Explicit sum over all three coordinates. No shared-angle factorization.
                score=(L+M)[:,None,None]+lp[:,:,None]+lx[:,None,:]+np.log(weights)[None,None]+np.log(weights)[None,:,None]
                p=softmax(score,axis=None).sum(2)
            else:
                score=(L+M)[:,None]+lp+lx+np.log(weights)[None]
                p=softmax(score,axis=None)
            return np.array([(p*angular(y,scale,H)).sum(),(p*y).sum()])
        for key in MODES:
            phase,w=(r,s[:,0])if key=='slope'else(a,prob[:,int(key=='jitter')])
            other=prediction(phase,w,key)
            error=max(abs(z[key][j]-other))
            rows.append(dict(m=m,h=h,dt=dt,item=j,key=key,error=error))
            if error>2.e-9:raise ArithmeticError(rows[-1])
    return rows
def run():
    rng=np.random.default_rng(2314600211)
    rows=[row for m in (2,3,4)for h,dt in ((1,.05),(4,.2),(8,.3))
          for row in verify(m,h,dt,rng)]
    write('condition_finite_check',rows)
    print(len(rows),max(r['error']for r in rows))
if __name__=='__main__':run()
