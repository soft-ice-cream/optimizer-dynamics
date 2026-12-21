from modal import *
import paired_stats as ps
def run():
    rows=[]
    cfg=[('pendulum',.06,.25),('pendulum',.06,.5),('pendulum',.06,1.),
         ('quartic',.06,1.),('quartic',.06,.5),('quartic',.015,1.)]
    for i,(case,eps,lam) in enumerate(cfg):
        models=learn(381000000+100000*i,case,eps,lam,extended=True)
        seed=382000000+100000*i
        x=measured(16384,seed,case,eps,lam)
        z,mode=predict(x,models,case)
        for key,v in z.items():
            shift=v.real.mean()/np.sqrt(.5*np.mean(abs(v)**2))
            rows.append(dict(case=case,eps=eps,lam=lam,key=key,degree=mode[key],shift=shift))
        print(case,eps,lam,{u['key']:round(float(u['shift']),3) for u in rows[-len(z):]},flush=True)
    save('modal_dev',rows)
if __name__=='__main__':run()
