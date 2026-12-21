"""Small exploratory comparison. Same seed use is deliberate across the development scripts."""
from ends_transport import *
from ends_data import DEVELOPMENT,trial
from ends_fit import fit,predict,score,load
from ends_features import extract
def run():
    rows=[]
    for i,(K,m,la)in enumerate(DEVELOPMENT):
        tau=la/K
        b=np.sqrt(K)*tau;norm=(AMP*b)**2
        te=load(trial(i,4))
        for u in range(4):
            # This preserves the marginal generator and independent batch streams.
            base=2101000000+i*100000+u*2000
            ds=[draws(512,K,m,base+j*4)for j in range(4)]
            d=tuple(np.concatenate(z) for z in zip(*ds))
            for mode in ('free','fixed','half','none','thermal','clock','reversed','intercept'):
                rng=np.random.default_rng(base+127)
                clock=time.perf_counter()
                y,M,T=couple(d,m,tau,rng,mode=mode)
                dt=time.perf_counter()-clock
                x=extract(y,m,tau)
                for r in (.005,.05,.5,2.):
                    c=fit(x,M,M*T,b,r)
                    p,a=predict(te['p'],c),predict(te['a'],c)
                    # Difference between log cosh contrast and posterior entropy.
                    f=np.arctanh(np.clip(T,-1.+1.e-14,1.-1.e-14))
                    info=np.mean(M*(f*T-np.log(np.cosh(f))))/norm
                    rows.append(dict(i=i,j=u,key=mode,r=r,K=K,m=m,la=la,elapsed=dt,
                        mean_M=M.mean(),max_M=M.max(),second=np.mean(M*T**2)/norm,leak=info,
                        **score(p,a,te,norm)))
            print(i,u,flush=True)
        save('ends_transport_dev',rows)
if __name__=='__main__':run()
