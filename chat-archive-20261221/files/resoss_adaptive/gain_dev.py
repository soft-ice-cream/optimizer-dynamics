"""Exploratory standardized signal check. No confirmatory seed overlap."""
from gain import *
from orbit_test import SETTINGS
def run():
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        tr=train(302000000+200000*i,eps,lam)
        x=hs.measured(32768,303000000+200000*i,eps,False,True,lam)
        g=np.random.default_rng(303100000+200000*i)
        sign=g.choice([-1.,1.],len(x))
        for amp in (0.,.2,.35,.55):
            obs=distort(x,sign*amp)
            o,a,p=output(obs,n,tr,amp,True)
            m={k:(y.real.mean()/np.sqrt(np.mean(abs(y)**2)))*np.sqrt(2*n) for k,y in o.items()}
            print(name,amp,round(a.mean(),2),round(((p>.5)==(sign>0)).mean(),2),
                 {str(k):round(float(y),2) for k,y in m.items() if not k.endswith('ridge')},flush=True)
            rows.extend(dict(case=name,amp=amp,estimate=a.mean(),accuracy=((p>.5)==(sign>0)).mean(),method=k,shift=v) for k,v in m.items())
    save('gain_dev',rows)
if __name__=='__main__':run()
