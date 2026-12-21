"""Independent test of the local BCE coefficient and its finite-step approximation.
The training input is the same null-only calibration pool used in the bias study.
All simulator interventions and graph labels below are restricted to evaluation.
"""
from graphchallenge_bridge import *
import graphchallenge_bias as bg
MODES=('baseline','temperature','post','bridge','channel')
def path(i):return ROOT/f'graphchallenge_localrisk_{i}.npz'
def fit(i):
    k,stress=CONF[i]
    train=sample(1024,5,k,bg.trial_seed(i),stress,True)
    seed=1885700000+1000*i
    cal,post=calibrate(train,seed)
    y=train.reshape(-1,2,k,P)
    c=np.concatenate([bridge_pair(y[j:j+128],cal,seed+100+j//128,'carrier')for j in range(0,len(y),128)])
    b=post['pair_temperature']
    bridge=c.mean(0).sum()/post['H'].sum()
    one=np.ones(2)
    W=dict(baseline=(one,one),temperature=(one,one*b),post=(one*post['pair_gain'],one*b),
           bridge=(one*bridge,one*b),channel=(post['gain'],post['temperature']))
    return cal,np.stack([W[m] for m in MODES])
def logits(F,weights,h):
    # 2-node graph. Each star contains exactly one binary variable.
    def part(u):
        # F shape [B,N=2,C=2,P=7,2,2]. The baseline term is zero after normalization.
        a=(h*u[0])[None,None,:,None]
        q=F[...,0,0]+a*(2.*F[...,0,1]+a*F[...,1,1])
        base=logsumexp(F[...,0,0],axis=-1)
        return ((logsumexp(q,axis=-1)-base)*u[1]).sum(axis=(1,2))
    return np.column_stack([part(w)for w in weights])
def runone(i):
    if path(i).exists():return load(path(i))
    cal,weights=fit(i)
    k,stress=CONF[i]
    audit=load(bg.path(i))
    risk=[];coef=[]
    for j in range(32):
        seed=bg.trial_seed(i)+5000+10*j
        d,minus,pfine,mfine=bg.pair(k,stress,seed)
        F=factors(d['free'],cal)
        s,H=differentiate(F)
        assert np.max(abs(audit['S'][j]-s))<1.e-10
        w=weights[:,0]*weights[:,1]
        R=[];P0=[]
        for h,yp,ym,key in ((DT,d['real'],minus,'micro'),(DT/2.,pfine,mfine,'micro_half')):
            c=audit[key][j]
            obj=((s@w.T)**2-2.*(c@w.T))/8.
            P0.append((obj[:,:1]-obj).mean(0))
            zero=np.logaddexp(0.,logits(F,weights,h))+np.logaddexp(0.,logits(F,weights,-h))
            one=np.logaddexp(0.,-logits(factors(yp,cal),weights,h))
            one+=np.logaddexp(0.,-logits(factors(ym,cal),weights,-h))
            loss=.25*(one+zero)
            R.append((loss[:,:1]-loss).mean(0)/h**2)
        coef.append(P0);risk.append(R)
    z=dict(coeff=np.array(coef),risk=np.array(risk),weights=weights)
    np.savez(path(i),**z)
    return z
def run():
    out=[]
    for i in (1,3,0,2):
        tic=time.perf_counter()
        z=runone(i)
        for k,mode in enumerate(MODES):
            if k==0:continue
            w=z['weights'][k,0]*z['weights'][k,1]
            for j,h in enumerate((DT,DT/2.)):
                a=z['coeff'][:,j,k];b=z['risk'][:,j,k]
                c,l,u=ci(a);m,r,s=ci(b);d,e,v=ci(b-a)
                out.append(dict(i=i,mode=mode,h=h,n=8192,wr=w[0],wa=w[1],coefficient=c,lo=l,hi=u,
                                measured=m,test_lo=r,test_hi=s,excess=d,diff_lo=e,diff_hi=v))
        save('graphchallenge_localrisk',out)
        print(i,round(time.perf_counter()-tic,2),[(x['mode'],round(float(x['coefficient']),6),round(float(x['measured']),6))
                                                for x in out[-8:]if x['h']==DT/2.],flush=True)
if __name__=='__main__':run()
