from learn_integral import *
from orbit_test import SETTINGS
def dev():
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        s=605000000+200000*i
        models={}
        for law,L in [('raw',1),('orbit5',5)]:
            x=paths(3840//L,s,eps,lam,law).reshape(-1,12,2)
            z=features(coordinates(x,eps,lam))
            y=score(x,eps,lam)
            for steps in (60,600):
                models[law+str(steps)]=train(z,np.ones_like(y),s+50,steps=steps,L=L)
                models[law+'_kd'+str(steps)]=train(z,y,s+50,steps=steps,L=L)
        x=hs.measured(32768,s+10000,eps,False,True,lam)
        c=coordinates(x,eps,lam)
        z=features(c)
        out=dict(analytic=score(x,eps,lam),basic=basic(z),quadrature=integrate(c),small=integrate(c,6))
        for k,m in models.items():out[k]=forward_net(z,m)
        for key,w in out.items():
            shift=np.sqrt(n*2.)*w.real.mean()/np.sqrt(np.mean(abs(w)**2))
            err=np.mean(abs(w-out['analytic'])**2)/np.mean(abs(out['analytic'])**2)
            rows.append(dict(case=name,key=key,shift=shift,relative_mse=err))
        print(name,{r['key']:tuple(round(float(r[k]),4) for k in ('shift','relative_mse')) for r in rows[-len(out):]},flush=True)
    save('integral_dev',rows)
if __name__=='__main__':checks();dev()
