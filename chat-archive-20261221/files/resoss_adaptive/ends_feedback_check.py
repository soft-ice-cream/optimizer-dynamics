"""Direct covariance solve, change-of-chart reversal and replay against original physics."""
from ends_feedback import *
def direct():
    rng=np.random.default_rng(2115000000);rows=[]
    for n in (1,2,3,6,12,48,96):
        x=np.arange(n)
        Q=np.minimum.outer(x,x)+.5-np.eye(n)/6.
        for mu in (1.e-15,1.e-9,1.e-4,.001,.1,2.,6.,9.,1.e3,1.e6):
            z=rng.normal(size=(2,20))
            f=z[0,None,:]+(x[:,None]+.5)*z[1,None,:]
            v=np.linalg.solve(np.eye(n)+Q*mu,f)
            ref=np.stack([v.sum(0),v[1:].sum(0)],axis=1)
            est=np.asarray([green_pair(mu,n,a,b)for a,b in z.T])
            err=np.max(abs(ref-est)/(1.+abs(ref)))
            rows.append(dict(n=n,mu=mu,err=err))
            assert err<1.e-8,(mu,n,err)
    save('ends_feedback_green',rows)
    print('covariance solve',max(a['err']for a in rows),flush=True)
def forces_check():
    rng=np.random.default_rng(2115001234)
    errors=[]
    for m in (1,2,3):
        P=ori.carriers(m)
        for k in range(24):
            x=(rng.normal(size=2)+1j*rng.normal(size=2))*(.5 if k<12 else 3.5)
            a=2.*np.pi*np.array([1.,m])[:,None]*np.arange(S)/S
            q=np.sqrt(2.)*(np.exp(1j*a)*x[:,None]).real
            z=np.stack([derivatives(*r,m)[:2]for r in q.T]).T
            r=(1j*np.exp(-1j*a)*z).mean(1)/np.sqrt(2.)
            errors.append(np.max(abs(r-forces(*x,m,P))))
    print('carrier',max(errors),flush=True)
    assert max(errors)<1.e-9
def replay(cap=1.,kind='average',suffix=''):
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,.03),(12,.36),(12,1.),(48,.1),(12,8.64)):
            seed=2115200000+m*100000+K*1000+int(la*100)
            d=draws(256,K,m,seed)
            tau=la/K
            def generate(d,rng):
                return bundle(d,m,tau,rng,details=True,cap=cap,kind=kind)
            x=generate(d,np.random.default_rng(seed+5))
            s=x['s']
            shift=(2.*AMP*s[:,None,None,None])
            dh=d[7]+shift*x['heat'];dc=d[8]+shift*x['clk']
            alt=d[:7]+(dh,dc,d[9])
            class Turn:
                def random(self,n):return np.where(s>0.,1.,0.)
            a=generate(alt,Turn())
            def square(v):return np.sum(abs(v.reshape(len(v),-1))**2,1)
            def cw(v):
                f=v.copy();f[mask(d),:,1]=0.
                return square(f)
            expected=x['jp']-x['jn']+.5*s*(square(dh)-square(d[7])+cw(dc)-cw(d[8]))
            ratio=abs(expit(expected)-x['w']).max()
            ym=M=L=0.
            for b,key,k,r in ((1.,'xp','p','Tp'),(-1.,'xn','a','Ta')):
                off=AMP*(s-b)[:,None,None,None]
                h=forward(d,m,b*AMP,tau,x[key],d[7]+off*x['heat'],d[8]+off*x['clk'])
                ym=max(ym,abs(h-x[k]).max())
                shift=x[k]-(x['p']if b<0 else x['a'])
                err=d[9][:,:,:,0]+1j*d[9][:,:,:,1]
                ell=expected+.5*b*(square(err+shift/d[6][:,None,:])-square(err))
                L=max(L,abs(x[r]-np.tanh(.5*ell)).max())
            rev=max(abs(a[k]-x[k]).max()for k in ('heat','clk','p','a','w','Tp','Ta'))
            H=x['heat'];V=x['clk']
            first=tuple(v.copy()for v in d)
            first[7][:,1:]*=-1.;first[8][:,1:]*=-1.;first[9][:]*=-1.
            test=generate(first,np.random.default_rng(seed+5))
            future=max(abs(test[k][:,:2]-x[k][:,:2]).max()for k in ('heat','clk'))
            assert future==0.
            print(m,K,la,'replay/ratio/labels/reverse',ym,ratio,L,rev,flush=True)
            posterior=max(abs(a[k]-x[k]).max()for k in ('w','Tp','Ta'))
            assert max(ym,ratio,L,posterior)<1.e-8
            if cap>0.:assert rev<1.e-8
            rows.append(dict(m=m,K=K,la=la,cap=cap,kind=kind,obs=ym,logit=ratio,label=L,swap=rev,
               posterior=posterior,causal=future,trigger=int(x['info'][:,5].sum()),
               radius=x['info'][:,4].max(),swap_ok=int(rev<1.e-8)))
    save('ends_feedback_check'+suffix,rows)
if __name__=='__main__':
    direct();forces_check()
    replay(0.,'exact','_uncapped')
    replay(1.,'exact','_capped')
    replay()
