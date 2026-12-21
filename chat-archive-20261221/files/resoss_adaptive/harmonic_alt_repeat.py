"""Exploratory training variability. Four training draws, one shared development set."""
from common import np,save,record,ROOT
import harmonic_alt_fit as hf
import harmonic_alt_stein as hs
import node_physics as phys

def study():
    rows=[];summary=[]
    for j,eps in enumerate(hf.EPS):
        seed=1360500000+10000*j
        d=phys.singletons(4096,seed,eps,smoothed=True)
        truth=d['sm'],d['su']/eps
        for k in range(4):
            base=(1360100000 if not k else 1360700000+100000*k)+10000*j
            y=phys.singletons(4096,base,eps,smoothed=False)['y']
            for n,energy in ((1024,'raw'),(4096,'raw'),(4096,'phase')):
                out=dict(eps=eps,seed=base,dev=seed,n=n,energy=energy)
                for mode,deg in [('derivative',2),('derivative',3),('slope',3),('lag1',3),('chirp',3),('transport',3)]:
                    f=hs.fit(y[:n],eps,mode,energy,deg,.01)
                    s=hs.predict(d['y'],f)
                    out[mode+str(deg)]=float(hf.efficiency(s,truth)['signed'])
                    if k==0 and n==4096 and mode=='transport':
                        prev=hs.load(ROOT/f'harmonic_alt_transport_{energy}_{j}.npz')
                        err=np.max(abs(prev['w']-f['w']))
                        if err>1.e-7:raise ArithmeticError(f'Weights changed by {err}.')
                rows.append(out)
                print(out,flush=True)
        for n,energy in ((1024,'raw'),(4096,'raw'),(4096,'phase')):
            a=[r for r in rows if r['eps']==eps and r['n']==n and r['energy']==energy]
            p=np.array([r['transport3'] for r in a])
            for key in ('derivative2','derivative3','slope3','lag13','chirp3','transport3'):
                v=np.array([r[key] for r in a])
                summary.append(dict(eps=eps,n=n,energy=energy,key=key,mean=v.mean(),train_sd=v.std(ddof=1),
                        vs_transport=(v-p).mean(),diff_sd=(v-p).std(ddof=1)))
        save('harmonic_alt_repeat_dev',rows)
        save('harmonic_alt_repeat_summary',summary)
if __name__=='__main__':study()
