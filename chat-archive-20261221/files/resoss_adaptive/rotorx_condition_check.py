"""Direct matrix posterior, finite differentiation and group-action checks."""
from rotorx_condition import *
def compare():
    rng=np.random.default_rng(2314600100)
    rows=[]
    query={'x':(1.,0.),'y':(0.,1.),'joint':(1.,1.),'reverse':(-1.,1.)}
    n=12;N=64
    for m in (2,3,4):
        x=rng.normal(size=(n,4,H,2))+1j*rng.normal(size=(n,4,H,2))
        o=rng.normal(size=(n,3,2,2))+1j*rng.normal(size=(n,3,2,2))
        for prior in PRIORS:
            X,Y,u=fields(x,o,m,N,prior,np.zeros(n))
            for h in (1,8):
                rates={'base':([0.],[0.],[1.])}
                for key,(p,q)in query.items():
                    for j,t in enumerate((.0004,.0002)):
                        rates[key+str(j)]=([p*t,-p*t],[q*t,-q*t],[.5,.5])
                out=evaluate(X,Y,u[:,:,0,0],u[:,:,0,1],h,rates)
                # At independent selected grid nodes, compare direct
                # inversion with the frequency-wise rank-one update.
                profile_error=0.
                for w in (0,1,13,42):
                    theta=2.*np.pi*w/N
                    v,_,_=check(x,o[:,:,0],m,h)
                    for b,F in enumerate((X,Y)):
                        mode=1 if b==0 else m
                        a=v[:,:,:,b].transpose(0,2,1)
                        reg,nu=prior_diagonal(a,prior)
                        z=a*char(-mode*theta*I[:,None])
                        phase=char(theta*(H-1+h))
                        cur=u[:,:,0,b]
                        pred=posterior(z,cur/phase**mode,temporal(h,.2),reg[:,None,:])
                        p,s,l=condition(pred,np.ones((1,1)))
                        mu=phase**mode*p[:,0]
                        target=s[:,0]
                        S0=pred['spatial']
                        direct=-nu*np.linalg.slogdet(S0)[1]-np.linalg.slogdet(S0[:,1:,1:])[1]+l[:,0]*nu/H
                        res=observation(F,cur);q=delta_terms(res,phase)
                        A=q[0][:,w]
                        y=q[3][:,w]
                        B=res['c'][:,w]*A
                        logp=F['logp'][:,w]-nu*np.log(A)
                        if w==0:
                            if b==0:ref=[]
                            ref.append(logp-direct)
                        profile_error=max(profile_error,abs(y-mu).max(),abs(B-target).max(),
                                       abs(logp-direct-ref[b]).max())
                base_err=abs(out['base']-out['static']).max()
                err=0.
                for key,(a,b)in query.items():
                    val=a*a*out['x']+b*b*out['y']+a*b*out['cross']
                    fd=[(out[key+str(j)]-out['base'])/t**2 for j,t in enumerate((.0004,.0002))]
                    ref=(4.*fd[1]-fd[0])/3.
                    err=max(err,np.max(abs(ref-val)/(1.+abs(val))))
                if max(base_err,profile_error)>1.e-8 or err>2.e-5:raise ArithmeticError((base_err,profile_error,err))
                rows.append(dict(m=m,h=h,key=prior,direct=profile_error,static=base_err,derivative=err))
    print('checks',max(r['direct']for r in rows),max(r['derivative']for r in rows),flush=True)
    write('condition_check',rows)
def reality():
    rows=[];rng=np.random.default_rng(2314600101)
    for tag in ('rotor','d10','d30'):
        for m in (2,3,4):
            d,x,q=arrays(tag,m)
            idx=np.arange(1,len(x),109)
            x=x[idx];q=q[idx]
            for kind in PRIORS:
                t=time.perf_counter()
                n=2048
                signal=batch(x,q,m,GRIDS[tag],n,kind,details=True)
                duration=time.perf_counter()-t
                hi=batch(x,q,m,GRIDS[tag],2*n,kind)
                err=max(np.max(abs(signal[k]-hi[k])/(1.+abs(hi[k])))for k in ('static','x','y','cross'))
                # Current peer gains and permutations preserve the hit sensor.
                gain=char(rng.normal(size=(len(x),4,2)))*rng.lognormal(size=(len(x),4,2))
                r=np.array([0,3,1,2])
                xx=(x*gain[:,:,None])[:,r]
                uu=(q*gain[:,1:,None])[:,r[1:]-1]
                uu[:,:,1:]*=.01j
                altered=batch(xx,uu,m,GRIDS[tag],n,kind)
                sym=max(abs(altered[k][:,0]-signal[k][:,0]*unit(gain[:,0,1,None])).max()for k in ('static','x','y','cross'))
                if sym>1.e-5:raise ArithmeticError((tag,m,kind,sym))
                row=dict(tag=tag,m=m,key=kind,samples=len(x),error=err,symmetry=sym,
                      width=signal['width'].mean(),width_extra=signal['width_extra'].mean(),seconds=duration)
                rows.append(row)
            print(tag,m,'err',max(r['error']for r in rows[-3:]),'widths',
                [round(r['width_extra'],1)for r in rows[-3:]],flush=True)
    write('condition_real_check',rows)
if __name__=='__main__':compare();reality()
