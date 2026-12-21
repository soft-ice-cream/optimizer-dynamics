"""Within-period relative-phase damping, using saved training/development paths."""
from common import *
from gainlocal_dev import CAND
from gainlocal import equation
from gainlocal_integral import posterior
from gainlearn_data import path
from period_store import load
from duo_net import metrics
def options():
    out={}
    for k in ('base','medium','dense'):
        for v in ((0.,.5,1.,1.5)if k!='dense'else (0.,1.)):
            out[k+str(v)]=dict(CAND[k],dephase=v)
    for name,kw in [('early',dict(phase='direct')),('fixed',dict(radial='fixed')),
                    ('blur0',dict(radius_blur=0.)),('refine',dict(phase_passes=2)),
                    ('raw',dict(radial='raw')),('rad2',dict(radial_gain=2.)),
                    ('rad05',dict(radial_gain=.5)),('warm',dict(shift=0.)),
                    ('late',dict(shift=1.)),('no_force',dict(response=False)),
                    ('no_micro',dict(within=False)),('no_wrap',dict(wrap=False)),
                    ('noprior',dict(prior=0)),('low',dict(prior=0,sensor=0,clock=1)),
                    ('low3',dict(prior=0,sensor=0,clock=3)),
                    ('limit',dict(span=.4)),('limit2',dict(span=1.3))]:
        out['base_'+name]=dict(kw,dephase=1.)
    return out
def run(m):
    v=[]
    for u in (0,1):
        d=load(path(m,u))['test']
        t=d['t'];y=d['obs']
        for k,kw in options().items():
            tr=time.perf_counter()
            z=np.concatenate([equation(y[j:j+256],m,**kw)for j in range(0,len(y),256)])
            s=posterior(z,t)[:,:4]
            ref=d['ref_prior']
            if k in ('base0.0','medium0.0','dense0.0'):
                r=d['ref_'+('prior'if k.startswith('base')else k[:-3])]
                e=abs(s-r).max()
                assert e<1.e-9
            a=s[:,0]-ref[:,0]
            v.append(dict(m=m,u=u,key=k,seconds=time.perf_counter()-tr,delta=a.mean(),se=a.std()/np.sqrt(len(a)),
                **metrics(s,t)))
            save(f'gainlocal_phase_{m}',v)
            print(m,u,k,round(v[-1]['seconds'],2),round(a.mean(),6),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
