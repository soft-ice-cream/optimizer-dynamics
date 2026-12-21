"""Finite-damping marginal angular gradient in the original microstep model."""
from orbit_sign import *
def experiment(K,seed,n=24576,s=1.,gamma0=.0003):
    gamma=gamma0/K**3
    D,p,v,limit=radial(K,s)
    d0=p[2]*(v[2]-1.)-p[1]*(v[1]-1.)
    b=weights(s)
    theta=d0/b
    vnew=np.array([1.,1.-theta,1.+theta])
    d=Spec(m=3,K=K,nu=s,tau=1.,heat=1.,gamma=(gamma,gamma),detune=0.)
    z=np.array([1.,.65],complex)
    t=np.array([0.,0.])
    _,a=input_data(z[None],t[None],d)
    parts=[]
    for i in range(0,n,2048):
        r=min(2048,n-i)
        e,c=draws(r,d,seed+i//2048)
        q=physical(np.tile(z,(r,1)),np.tile(t,(r,1)),e,c,d)
        raw=q['heat'][:,:,0].sum(1).real/(d.factors[1][0]*sqrt(K*S*D)/2.)
        Y=stack(q['end'])
        h=local(Y,z,d,a,vnew)
        if i==0:
            subset=np.unique(np.r_[np.arange(32),h[:,2].argmax(),h[:,3].argmax(),abs(h[:,4]).argmax()])
            chk=local(Y[subset],z,d,a,vnew,.3,22.,48000)
            err=abs(chk[:,4]-h[subset,4]).max()
        W=gates(q['phi'][:,-1]);f=W[:,2]-W[:,1]
        w=c.reshape(r,-1)*(2.*s/sqrt(K*S))
        phi=w.cumsum(1)-w
        V=(1.-np.cos(phi+np.arange(K*S)*(4.*pi/S)).mean(1))/D
        Z=f*(raw*raw-1.)
        v0=f*(V-1.)
        parts.append(np.column_stack([h[:,4],Z,v0,h[:,1],h[:,2]]))
    g,z0,v0,gain,edge=np.concatenate(parts).T
    assert np.isfinite(g).all() and err<1.e-6
    rows=[]
    for name,u in [('ordinary',g),('thermal_rb',g-z0+v0),('full',g-z0+d0)]:
        x=gain-.5*theta*(z0-d0)
        loss=u-d0
        V=u.var(ddof=1)
        r=dict(K=K,s=s,n=n,seed=seed,gamma=gamma,method=name,mu0=d0,J=b,target=d0**2/(4.*b),
               mean=u.mean(),se=u.std(ddof=1)/sqrt(n),variance=V,relative=V/d0**2,scaled=K*K*V,
               delta=K*loss.mean(),theta=theta,gain=x.mean(),gain_se=x.std(ddof=1)/sqrt(n),
               gain_raw=gain.mean(),gain_raw_se=gain.std(ddof=1)/sqrt(n),err=err,edge=edge.max())
        for N in (1,8,32,128):
            sample=u[:(n//N)*N].reshape(-1,N).mean(1)
            r['wrong_'+str(N)]=np.mean(sample<0.)
        rows.append(r)
        print(K,name,*['%.5g'%r[key]for key in ('mu0','mean','relative','wrong_32','target','gain','gain_se','err')],flush=True)
    return rows
def main(count=24576):
    rows=[]
    for i,K in enumerate((1,2,4,8,16)):
        rows.extend(experiment(K,3961300000+1000*i,count))
    save('orbit_sign_observed',rows)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
