"""Find the error sources in the pilot, holding the actual observations fixed."""
from common import *
from gainlocal_dev import CAND
from gainlocal import equation
from gainlocal_integral import posterior
from gainlearn_data import path
from period_store import load
from duo_net import metrics
def settings():
    base=dict(dephase=1.,phase_passes=2)
    opts=[
        ('nominal',{}),('first',dict(phase_passes=1)),('shift0',dict(shift=0.)),
        ('shift8',dict(shift=.8)),('prior5',dict(prior=5)),('prior8',dict(prior=8)),
        ('clock3',dict(clock=3)),('clock4',dict(clock=4)),('clock6',dict(clock=6)),
        ('clock8',dict(clock=8)),('s2',dict(sensor=2)),('h2',dict(thermal=2,prior=5)),
        ('unbound',dict(response=False)),('simple',dict(within=False)),
        ('filter3',dict(phase_passes=3)),('filter4',dict(phase_passes=4)),
        ('direct',dict(phase='direct')),('rad3',dict(radial_gain=3.)),
        ('rad0',dict(radius_blur=0.)),('rad15',dict(radius_blur=1.5)),
        ('noise0',dict(radius_noise=0.)),('noise2',dict(radius_noise=2.)),
        ('shrink3',dict(shrink=3.)),('shrink03',dict(shrink=.3)),
        ('shrink01',dict(shrink=.1)),('phase0',dict(dephase=0.)),('phase15',dict(dephase=1.5)),
        ('phase2',dict(dephase=2.)),('jac0',dict(jacobian=0.)),('jac2',dict(jacobian=2.)),
        ('blur0',dict(blur=0.)),('blur2',dict(blur=2.)),
        ('blur5',dict(blur=5.)),('blur10',dict(blur=10.)),
        ('med',CAND['medium']),('dense',CAND['dense']),
        ('med0',dict(CAND['medium'],response=False)),
        ('med3',dict(CAND['medium'],phase_passes=3,clock=4)),
        ('med6',dict(CAND['medium'],clock=6)),
        ('med0rad',dict(CAND['medium'],radial_gain=3.,shrink=3.)),
        ('medblr',dict(CAND['medium'],blur=5.)),('medjac',dict(CAND['medium'],jacobian=0.)),
        ('medsimple',dict(CAND['medium'],within=False)),
        ('medsimpler',dict(CAND['medium'],within=False,response=False)),
        ('deep4',dict(CAND['dense'],clock=4)),('deep6',dict(CAND['dense'],clock=6))]
    return {name:dict(base,**p)for name,p in opts}
def run(m,num=4,n=4096):
    rows=[]
    for u in range(num):
        q=load(path(m,u))['test']
        y=q['obs'][:n];t=q['t'][:n]
        for k,kw in settings().items():
            start=time.perf_counter()
            z=np.concatenate([equation(y[i:i+256],m,**kw)for i in range(0,n,256)])
            mid=time.perf_counter()
            v=posterior(z,t)[:,:4]
            end=time.perf_counter()
            a=v[:,0]-q['ref_dense'][:n,0]
            rows.append(dict(m=m,u=u,key=k,delta=a.mean(),se=a.std(ddof=1)/np.sqrt(n),
                    prep=(mid-start)*1.e6/n,calc=(end-mid)*1.e6/n,**metrics(v,t)))
            save(f'gainlocal_screen_{m}',rows)
            print(m,u,k,round(a.mean()*1000,4),round(end-start,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
