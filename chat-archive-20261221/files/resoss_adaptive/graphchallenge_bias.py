"""Bias audit only. Privileged microstep and clock references are isolated
from the observation-only training and frozen evaluation code.
"""
from graphchallenge_response import *
def trial_seed(i):return 1886000000+i*100000
def path(i):return ROOT/f'graphchallenge_bias_{i}.npz'
def pair(k,stress,seed,n=256):
    def draw(lam,extra=False):
        return replay.simulate(n,2,k,seed,strength=lam,stress=stress,paired=extra,prob=1.)
    d=draw(DT,True)
    return d,draw(-DT)['real'],draw(.5*DT)['real'],draw(-.5*DT)['real']
def simulate_check(i):
    seed=trial_seed(i)
    k,stress=CONF[i]
    tr=sample(1024,5,k,seed,stress,True)
    cal=calibration(tr)
    values=[]
    for l in range(32):
        orig=seed+5000+l*10
        d,minus,pfine,mfine=pair(k,stress,orig)
        y=d['free']
        S,H=summaries(y,cal)
        def diff(plus,minus,h=DT):
            return (summaries(plus,cal)[0]-summaries(minus,cal)[0])/(2.*h)
        C=dict(micro=diff(d['real'],minus),micro_half=diff(pfine,mfine,DT/2.))
        def exact(sign):
            return replay.replay(y,d['A'],DT,sign*DT,'known',clock=d['clock'],gamma=d['gamma'],wave=True)
        C['known']=diff(exact(1.),exact(-1.))
        for kind in ('constant','phase','prior','nominal','mean','post'):
            C[kind]=responsiveness(y,cal,orig+5,kind)
        C['post_half']=responsiveness(y,cal,orig+5,'post',DT/2.)
        values.append(dict(S=S,H=H,**C))
    block={a:np.stack([v[a] for v in values])for a in values[0]}
    np.savez(path(i),**block)
    return block,cal
def audit(i):
    if path(i).is_file():
        z=load(path(i))
        k,stress=CONF[i]
        tr=sample(1024,5,k,trial_seed(i),stress,True)
        cal=calibration(tr)
    else:z,cal=simulate_check(i)
    rows=[];fits={}
    S=z['S'].reshape(-1,2);H=z['H'].reshape(-1,2)
    for k,v in z.items():
        if k in ('S','H'):continue
        fits[k]=estimates(S,H,v.reshape(-1,2))
        d=v-z['micro']
        for j in ('r','a','joint'):
            def take(x):
                if j=='joint':return np.sum(x,axis=-1)
                return x[...,int(j=='a')]
            units=take(z['H']).mean()
            o=take(v).mean()
            m,l,h=ci(take(d).mean(1))
            Href=take(z['micro']).mean()
            rows.append(dict(i=i,method=k,channel=j,n=len(S),C=o,H=units,alpha=o/units,
                             delta=m,lo=l,hi=h,bias=m/Href,err_alpha=m/units,
                             rms=np.sqrt(np.mean(take(d)**2))))
    return rows,fits,cal
def paired(i,fits,cal):
    # A separate hold-out. Even the oracle is restricted to 2-node derivatives.
    p=1 if i==4 else i
    K,stress=CONF[p];n=10 if i==4 else 5
    y,t=sample(4096,n,K,trial_seed(p)+(50000 if i==4 else 30000),stress,False)
    bn=128 if i!=4 else 40
    vals=[]
    modes=('micro','known','phase','mean','nominal','post')
    out={(kind,k):[] for kind in ('pair','channel') for k in modes}
    for j in range(0,len(y),bn):
        F=factors(y[j:j+bn],cal)
        for kind,mode in out:
            out[kind,mode].append(apply_calibration(F,fits[mode],kind))
    curves={k:np.concatenate(g)for k,g in out.items()}
    risk={k:np.logaddexp(0.,x*(1.-2.*t)).mean(1)for k,x in curves.items()}
    for (kind,k),x in curves.items():
        m,l,h=ci(risk[kind,k]-risk[kind,'micro'])
        vals.append(dict(i=i,method=kind,mode=k,n=len(y),**metric(t,x),delta=m,lo=l,hi=h))
    return vals
def run():
    records=[];test=[]
    for i in (3,1,0,2):
        tm=time.perf_counter()
        r,fits,cal=audit(i)
        records.extend(r);save('graphchallenge_bias',records)
        test.extend(paired(i,fits,cal))
        if i==1:test.extend(paired(4,fits,cal))
        save('graphchallenge_bias_holdout',test)
        print(i,round(time.perf_counter()-tm,2),
              [(a['method'],round(a['alpha'],5),round(a['bias'],5))for a in r if a['channel']=='joint'],flush=True)
if __name__=='__main__':run()
