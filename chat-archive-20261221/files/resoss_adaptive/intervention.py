"""Factorial counterfactuals. Clustering unit includes both clocks and all signed couplings."""
from resonance import *
from angle_net import transform
MODELS={
    'linear':LABELS['linear'],'constant':LABELS['constant'],'diag':LABELS['diag'],
    'gauge':LABELS['gauge_amp'],'phase':replace(LABELS['gauge_amp'],transfer=0.),
    'opposite':replace(LABELS['gauge_amp'],transfer=-1.),
    'wrong':replace(LABELS['gauge_amp'],ratio=1),
    'signed':LABELS['signed_amp'],'signed_opp':replace(LABELS['signed_amp'],transfer=-1.)}
CENTERS=['linear','diag','constant','phase','opposite','wrong','gauge','signed_opp']
PAIRS=[('constant','linear'),('constant','diag'),('diag','linear'),('gauge','constant'),
    ('gauge','diag'),('gauge','phase'),('gauge','opposite'),('gauge','wrong'),('signed','gauge'),
    ('signed','signed_opp'),('signed','diag')]
SWITCH=(0,1,-1)
N=256;B=64
def latent(n,seed,stress,shared,sign):
    p=params(n,seed,stress)
    p['shared'][:]=shared
    p['nonlinear'][:]=sign!=0
    p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*sign
    return p
def draw(n,seed,stress,shared,sign,eps=.06):
    p=latent(n,seed,stress,shared,sign)
    z=high(p,seed+1,eps,H,False)[0]
    x=z+noise(p,seed+2,12)
    # Both scores use the same history; the raw score and the integrated control share the future noise.
    y=[transform(x,future(p,z[:,-1],seed,eps,k)) for k in ('raw','step')]
    return x,y
def block_values(seed,stress):
    result=np.empty((2,3,len(MODELS),2,4))
    for shared in (0,1):
        for k,sign in enumerate(SWITCH):
            x,y=draw(N,seed,stress,bool(shared),sign)
            for j,spec in enumerate(MODELS.values()):
                coef,_,_=posterior(x,spec)
                result[shared,k,j]=np.stack([loss(coef,v).mean(0) for v in y])
    assert np.isfinite(result).all()
    return result
def run():
    t=time.perf_counter()
    for j,tag in enumerate(['std','stress']):
        out=[]
        for b in range(B):
            out.append(block_values(42000000+100000*j+100*b,bool(j)))
            if (b+1)%8==0:print(tag,b+1,'sec',round(time.perf_counter()-t,1),flush=True)
        np.savez_compressed(ROOT/f'intervene_{tag}.npz',scores=out,models=list(MODELS),signs=SWITCH)
def analyze():
    scores=[];differences=[]
    for case in ['std','stress']:
        with np.load(ROOT/f'intervene_{case}.npz') as z:
            v=z['scores'];assert list(z['models'])==list(MODELS)
        for i,score in enumerate(('raw','step')):
            for clock,values in [('mix',v.mean(1)),('independent',v[:,0]),('shared',v[:,1])]:
                w=values[:,:,:,i]
                low=w[:,0];signed=w[:,1:].mean(1)
                for group,y in [('all',.5*(low+signed)),('linear',low),('nonlinear',signed),('interaction',signed-low)]:
                    for j,name in enumerate(MODELS):
                        scores.append(dict(case=case,clock=clock,group=group,score=score,name=name,mse=y[:,j].mean(),
                          **{'lag'+str(h):y[:,j,t].mean() for t,h in enumerate(GRID)}))
                    for name,ref in PAIRS:
                        diff=y[:,list(MODELS).index(name)]-y[:,list(MODELS).index(ref)]
                        a,b,c=ci(diff.mean(1))
                        differences.append(dict(case=case,clock=clock,group=group,score=score,name=name,ref=ref,
                            change=a,lower=b,upper=c,**{'lag'+str(h):diff[:,t].mean() for t,h in enumerate(GRID)}))
    save('intervene',scores);save('intervene_changes',differences)
    for q in differences:
        if q['score']=='step' and q['group'] in ('all','interaction') and q['clock']=='mix':
            print(q['case'],q['group'],q['name'],q['ref'],*[round(1.e6*q[k]) for k in ('change','lower','upper')])
if __name__=='__main__':
    if not '--table' in sys.argv:run()
    analyze()
