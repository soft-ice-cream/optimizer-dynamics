"""Exploration of finite transport and sensor conditioning. No test-time access to noise."""
from ends_feedback import *
from ends_fit import fit,predict,score,load
from ends_data import DEVELOPMENT,trial
from ends_features import extract
def information(M,T):
    f=np.arctanh(np.clip(T,-1.+1.e-14,1.-1.e-14))
    return np.mean(M*(f*T-np.log(np.cosh(f))))
def run():
    rows=[]
    for i,(K,m,la)in enumerate(DEVELOPMENT):
        tau=la/K
        b=np.sqrt(K)*tau;norm=(AMP*b)**2
        te=load(trial(i,4))
        for u in range(4):
            base=2101000000+i*100000+u*2000
            ds=[draws(512,K,m,base+j*4)for j in range(4)]
            d=tuple(np.concatenate(z) for z in zip(*ds))
            for key,kwargs in [
                  ('full',{}),('mid',dict(kind='average')),('end',dict(kind='end')),
                  ('noinit',dict(mode='none')),('decay',dict(strength=.75)),('higher',dict(strength=1.25)),
                  ('heat',dict(angular=False)),('clock',dict(thermal=False)),('noforce',dict(force=False))]:
                rng=np.random.default_rng(base+127);start=time.perf_counter()
                data=bundle(d,m,tau,rng,**kwargs)
                dt=time.perf_counter()-start
                y,cur,t=pair(data)
                info=information(cur,t)/norm
                x=extract(y,m,tau)
                for f in (1.,.5,0.) if key in ('full','decay','mid')else(1.,):
                    y,M,T=pair(data,f)
                    for r in ((.005,.05,.5)if key=='full'else(.05,)):
                        c=fit(x,M,M*T,b,r)
                        pr,ar=predict(te['p'],c),predict(te['a'],c)
                        rows.append(dict(i=i,j=u,key=key,blend=f,r=r,K=K,m=m,la=la,elapsed=dt,
                            mass=cur.mean(),second=np.mean(M*T*T)/norm,leak=info,
                            process=data['info'][:,1].mean()/b**2,
                            sensor=data['shift'].mean()/norm,**score(pr,ar,te,norm)))
            print(i,u,flush=True)
        save('ends_feedback_dev',rows)
if __name__=='__main__':run()
