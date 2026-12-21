"""Paired observation-only development controls and a training-only latent response diagnostic."""
from common import np,save,record,ROOT
import harmonic_alt as ha
import harmonic_alt_compare as hc
import harmonic_alt_fit as hf
import harmonic_alt_stein as hs
import node_physics as phys
import five_free as ff
import five_net as fn

def oracle_direction(seed,eps,n=4096):
    # Companion diagnostic for the same simulated records. Uses hidden clocks.
    parts=[]
    for j in range(0,n,512):
        s=seed+10*(j//512)
        m=min(512,n-j)
        par=phys.parameters(m,1,s,eps)
        atoms=phys.randoms(par,s+1)
        q=np.zeros((m,2));p=np.zeros_like(q)
        angle=atoms[1][:,:,0]
        a=par['a']
        out=np.empty((m,ha.N,2))
        for t in range(ha.L):
            if t%2==0:out[:,t//2]=q
            p=a*(p-(.5 if t==0 else 1.)*ha.V[t]/ha.S)
            c=np.cos(angle[t])[:,None]
            w=np.sin(angle[t])[:,None]
            q,p=c*q+w*p,c*p-w*q
        parts.append(out)
    return np.concatenate(parts)

def checks():
    g=np.random.default_rng(1360600000)
    y=g.normal(size=(64,ha.N));e=.06
    p=np.exp(1j*ha.W*np.arange(ha.P))
    z=y.reshape(-1,ha.T,ha.P)@p.conj()
    f=np.repeat(z/abs(z),ha.S,axis=1)*np.exp(.5j*ha.W*np.arange(ha.L))
    Q=hs.transport(y,True)
    err=0.
    for j in range(2):
        x=f.conj()*ha.V[:,j]
        x[:,0]*=.5
        direct=-(f*(np.cumsum(x,1)-x)).imag/ha.S
        err=max(err,np.max(abs(Q[:,:,j]-direct[:,::2])))
    tone=g.normal(size=(64,2))@ha.C.T
    base=np.max(abs(hs.transport(tone)-ha.CD/ha.S))
    full=np.max(abs(hs.transport(tone,True)-ha.A))
    model=hs.fit(y,e,'transport',degree=2)
    w=hs.fit(y,e,'transport',degree=2,step=2.e-6)['w']
    h=np.linalg.norm(w-model['w'])/np.linalg.norm(w)
    pair=hs.predict(y,model)
    inv=hs.predict(-y,model)
    odd=max(np.max(abs(a+b)) for a,b in zip(pair,inv))
    out=dict(piecewise=err,carrier=base,full=full,step_relative=h,odd=odd)
    assert max(out.values())<1.e-6
    return out

def study():
    rows=[]
    diag=dict(algebra=checks(),gap=[])
    for j,eps in enumerate(hf.EPS):
        seed=1360100000+10000*j
        devseed=1360500000+10000*j
        y=phys.singletons(4096,seed,eps,smoothed=False)['y']
        d=phys.singletons(4096,devseed,eps,smoothed=True)
        truth=d['sm'],d['su']/eps
        test=d['y']
        given=oracle_direction(seed,eps)
        with np.load(ROOT/f'five_net_smooth_{j}.npz',allow_pickle=False) as f:net=dict(f)
        ref=hc.score(fn.forward(fn.extract(test,eps),net),truth)
        free=hc.score(ff.predict(test,ff.fit(y)),truth)
        print('dev',eps,'network',ref[0]['signed'],'radial',free[0]['signed'],flush=True)
        diag['gap'].append(dict(eps=eps,ref=ref[0],radial=free[0]))
        for energy in ('raw','phase'):
            outputs={};models={};error={}
            for mode in ('derivative','residual','physical','moment','mean','shuffled','slope','lag1','chirp',
                         'magnitude','conjugate','transport','transport_full','hidden'):
                G=given if mode=='hidden' else hs.shift(eps,mode,y)
                error[mode]=np.mean((G-given)**2)/np.mean(given**2)
                model=hs.fit(y,eps,mode,energy,3,.01,direction=G)
                models[mode]=model
                outputs[mode]=hc.score(hs.predict(test,model),truth)
            for mode,(v,s) in outputs.items():
                row=dict(eps=eps,n=len(y),train=seed,dev=devseed,energy=energy,mode=mode,
                         response_nmse=error[mode],**v,jack_se=hc.se(s))
                for key,(r,t) in (('derivative',outputs['derivative']),('transport',outputs['transport']),
                                  ('network',ref),('radial',free)):
                    row['vs_'+key]=v['signed']-r['signed']
                    row['vs_'+key+'_se']=hc.se(s-t)
                rows.append(row)
                print(energy,mode,'%.1f (%.1f), vs derivative %.1f (%.1f), G %.4f'%(
                       v['signed'],row['jack_se'],row['vs_derivative'],row['vs_derivative_se'],error[mode]),flush=True)
            # These weights contain no latent information.
            np.savez_compressed(ROOT/f'harmonic_alt_transport_{energy}_{j}.npz',**models['transport'])
            save('harmonic_alt_transport_dev',rows)
        record('harmonic_alt_transport_check',diag)
if __name__=='__main__':study()
