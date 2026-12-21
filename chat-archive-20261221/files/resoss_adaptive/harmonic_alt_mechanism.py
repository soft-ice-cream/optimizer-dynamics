"""Development factorial. Preserve the same innovation, initial and sensor draws across settings."""
from common import np,save
import harmonic_alt_stein as hs
import harmonic_alt_compare as hc
import node_physics as phys
import node_smoother as ns

def simulate(seed,speed,detuning,labels=False,n=2048,eps=.06):
    pieces=[]
    for k in range(0,n,512):
        s=seed+10*(k//512)
        p=phys.parameters(min(512,n-k),1,s,eps)
        p['speed']*=speed
        p['delta']*=detuning
        a=phys.randoms(p,s+1)
        y=phys.integrate(p,a)[0][:,0]
        d=dict(y=y)
        if labels:
            v=[p[key][:,0] for key in ('q0','p0','a','b','sigma')]
            q,u=ns.smooth(y,a[1][:,:,0].T,*v,p['h'])
            d.update(m=q,u=u/eps)
        pieces.append(d)
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}

def study():
    trainseed=1362100000;devseed=1362200000
    rows=[]
    for speed,detuning in [(0,0),(0,1),(1,0),(1,1)]:
        y=simulate(trainseed,speed,detuning)['y']
        d=simulate(devseed,speed,detuning,True)
        truth=d['m'],d['u']
        for energy in ('raw','phase'):
            outputs={}
            for mode in ('derivative','lag1','slope','chirp','transport'):
                model=hs.fit(y,.06,mode,energy,3,.01)
                outputs[mode]=hc.score(hs.predict(d['y'],model),truth)
            r,s=outputs['transport']
            for key,(v,w) in outputs.items():
                rows.append(dict(eps=.06,train=trainseed,dev=devseed,n=len(y),speed=speed,detuning=detuning,
                        energy=energy,mode=key,J=v['signed'],se=hc.se(w),gap=r['signed']-v['signed'],
                        gap_se=hc.se(s-w)))
            print(speed,detuning,energy,[(k,round(v['signed'],1)) for k,(v,_) in outputs.items()],flush=True)
        save('harmonic_alt_mechanism_dev',rows)
if __name__=='__main__':study()
