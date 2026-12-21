from orientation import *
from harmonic_net import handcrafted
def efficiency(Z):
    return Z.real.mean()/np.sqrt((abs(Z)**2).mean()*.5)
def run():
    rows=[]
    for eps,lam in [(.06,1.),(.06,.5),(.015,1.)]:
        seed=104000000
        kind='full'
        norm=normalizer(seed,eps,kind)
        X=hs.measured(32768,104200000,eps,False,True,lam)
        rng=np.random.default_rng(104250000)
        mult=np.exp(.5*rng.choice([-1.,1.],size=(len(X),1,1))*.35*CLOCK[None,:,None]/11*np.array([1.,-1.]))
        test=[representation(z,2,kind) for z in (X,X*mult)]
        def log(method,M):
            a,b=map(efficiency,M)
            rows.append(dict(eps=eps,lam=lam,key=method,base=a,opposed=b))
            print(method,*(round(float(q),4) for q in (a,b)),flush=True)
        print(eps,lam,flush=True)
        log('cross',[handcrafted(z)['cross'] for z in (X,X*mult)])
        log('swap',[handcrafted(z)['swap'] for z in (X,X*mult)])
        for law,r in [('paired',3),('raw',1),('difference',2),('anti',2)]:
            x=paths(12288//r,seed+50000,eps,lam,law)
            a=encode(x,kind=kind)
            for reg in (.03,.3,1.):
                w=ridge(a,norm,law,reg=reg)
                log(f'{law}_ridge_{reg}',[forward(z,w,norm) for z in test])
            for c in ([.1*lam**2*(eps/.06),.5] if law in ('paired','raw') else [.2]):
                for it in ([150,600] if law in ('paired','raw') else [600]):
                    w=fit(a,norm,law,c,seed+90000,steps=it)
                    log(f'{law}_net_{c}_{it}',[forward(z,w,norm) for z in test])
        save('orientation_dev',rows)
if __name__=='__main__':run()
