"""Separate ambiguity of the force coupling from model misspecification."""
from physics import *
from scipy.special import expit
from itertools import product
from compare import write
import time

def params(a,b,c,d):return (1.15*a,1.61*b,c,.18*d,.12*d)
def branches(obs,position,spec):
    a,r,_=obs
    m,P,lh=history(a,r,position,spec=spec,evidence=True)
    u,_,l=conditional((m,P),a,position,spec=spec)
    v,_,k=conditional((m,P),a,position,-1,spec=spec)
    return lh,u,l,v,k

def mix(u,l,v,k):return v+expit(l-k)*(u-v)
def evaluate(obs,position,true):
    a,r,y=obs
    n=y.shape[1]//2
    keep=lambda x: ((x-y)**2).reshape(H,2,n).mean(0)
    b=conditional(history(a,r,position),a,position,update=False)[0]
    independent=conditional(history(a,r,position),a,position,0)[0]
    record={'open':keep(b),'independent':keep(independent),
            'nominal':keep(mix(*branches(obs,position,'nominal')[1:])),
            'true_parameters':keep(mix(*branches(obs,position,true)[1:]))}
    # Sequential log-sum-exp accumulation across all 18 hypotheses.
    total=np.zeros_like(y)
    norm=np.zeros_like(y)
    peak=np.full_like(y,-np.inf)
    top=np.full(len(y[0]),-np.inf)
    chosen=np.zeros_like(y)
    for f1,f2 in product([.92,1.,1.08],repeat=2):
        lh,u,l,v,k=branches(obs,position,params(f1,f2,.9,1))
        mask=lh>top
        chosen[:,mask]=mix(u,l,v,k)[:,mask]
        top=np.maximum(top,lh)
        for z,logp in ((u,l),(v,k)):
            s=logp+lh
            new=np.maximum(peak,s)
            factor=np.exp(peak-new)
            w=np.exp(s-new)
            norm=norm*factor+w
            total=total*factor+z*w
            peak=new
    record.update(prefix_select=keep(chosen),grid=keep(total/norm))
    return record

def run():
    conditions={'fixed':(1,1,.9,1),'frequency':(1.06,.96,.9,1),'force':(1,1,.7,1),
                'sensors':(1,1,.9,1.5),'all':(1.06,.96,.7,1.5),
                'A':(.945,1.036,.80,1.25),'B':(1.044,1.071,.74,.85),'C':(1.12,.90,.78,1.3)}
    rows=[]
    packed={}
    rng=np.random.default_rng(709498)
    idx=rng.multinomial(512,np.full(512,1/512),size=2000).astype(float)
    for j,(name,t) in enumerate(conditions.items()):
        true=params(*t)
        seed=838150+(j if j>=5 else 0)*2001
        dr=drivers(seed,512,true)
        positions=POS if j>=5 else [.10,.50]
        allpos=[]
        for pos in positions:
            obs=observations(dr,pos)
            vals=evaluate(obs,pos,true)
            allpos.append(vals)
        allpos.append({k:np.mean([r[k] for r in allpos],axis=0) for k in allpos[0]})
        for pos,v in zip([*positions,'avg'],allpos):
            for method,l in v.items():
                if pos!='avg': packed.setdefault(f'{name}_{method}',[]).append(l.astype('f'))
                f=idx@np.column_stack([l.mean(0),v['nominal'].mean(0)])
                low,high=np.percentile(100*(1-f[:,0]/f[:,1]),[2.5,97.5])
                rows.append(dict(condition=name,pos=pos,method=method,stay=l[0].mean(),flip=l[1].mean(),
                        mse=l.mean(),gain_over_nominal=100*(1-l.mean()/v['nominal'].mean()),low=low,high=high))
        print(name,{k:round(float(v.mean()),4) for k,v in allpos[-1].items()},flush=True)
    write('mismatch',rows)
    np.savez_compressed(OUT/'mismatch_pairs.npz',**{k:np.stack(v) for k,v in packed.items()})
if __name__=='__main__':run()
