"""Additional bridge diagnostics. Privileged paths are restricted to this audit."""
from graphchallenge_bridge import *
import graphchallenge_bias as bg
import node_physics as phy
def path(i):return ROOT/f'graphchallenge_bridge_{i}.npz'
def study(i,cal,z):
    if path(i).is_file():return load(path(i))
    k,stress=CONF[i]
    vals=[]
    for l in range(32):
        B=256
        seed=bg.trial_seed(i)+5000+l*10
        y=replay.simulate(B,2,k,seed,strength=0.,stress=stress,paired=False)['real']
        s,h=summaries(y,cal)
        assert np.max(abs(z['S'][l]-s))<1.e-11 and np.max(abs(z['H'][l]-h))<1.e-11
        d=draw(y,cal,seed+5)
        # Diagnostic only, regenerate the exact microclock and damping.
        p=phy.parameters(B,2,seed,DT,stress)
        g=np.random.default_rng(seed+1)
        g.normal(size=(k*S,B,2))
        a=g.normal(size=(k*S,B,2)).transpose(1,2,0)*np.sqrt(p['h'])*p['speed'][...,None]
        a+=p['h']*p['delta'][...,None]
        truth=dict(d,a=a,G=p['gamma']*DT)
        avg=draw(y,cal,seed+5,sample=False)
        A=np.broadcast_to(np.array([[0.,1.],[1.,0.]]),(B,2,2))
        def response(mode,d):
            q=source(y,d,mode,seed+5)
            plus=apply_force(y,d,q,A,DT);minus=apply_force(y,d,q,A,-DT)
            return (summaries(plus,cal)[0]-summaries(minus,cal)[0])/(2.*DT)
        row={mode:response(mode,d)for mode in ('carrier','interp','smooth','sample')}
        row['mean']=response('smooth',avg)
        for mode in ('interp','smooth'):row['true_'+mode]=response(mode,truth)
        vals.append(row)
    z0={k:np.stack([a[k]for a in vals])for k in vals[0]}
    np.savez(path(i),**z0)
    return z0
def audit(i):
    seed=bg.trial_seed(i)
    k,stress=CONF[i]
    cal=calibration(sample(1024,5,k,seed,stress,True))
    z=load(bg.path(i))
    values=study(i,cal,z)
    rows=[];fits={}
    ref=z['micro'].sum(2)
    H=z['H'].sum(2)
    for key,x in dict(micro=z['micro'],post=z['post'],**values).items():
        fits[key]=estimates(z['S'].reshape(-1,2),z['H'].reshape(-1,2),x.reshape(-1,2))
        v=x.sum(2)
        delta=v-ref
        m,lo,hi=ci(delta.mean(1))
        rows.append(dict(i=i,key=key,n=v.size,alpha=v.mean()/H.mean(),rel=m/ref.mean(),delta=m,lo=lo,hi=hi,
                         rms=np.sqrt(np.mean(delta**2)),diff_to_post=(v-z['post'].sum(2)).mean()))
    return rows,fits,cal
def held(i,fit,cal):
    p=1 if i==4 else i
    K,stress=CONF[p];n=10 if i==4 else 5
    y,t=sample(4096,n,K,bg.trial_seed(p)+(50000 if i==4 else 30000),stress,False)
    size=96 if i!=4 else 40
    out={k:[]for k in fit}
    for j in range(0,len(y),size):
        F=factors(y[j:j+size],cal)
        for k in out:out[k].append(apply_calibration(F,fit[k],'pair'))
    preds={k:np.concatenate(v)for k,v in out.items()}
    losses={k:np.logaddexp(0.,v*(1.-2.*t)).mean(1)for k,v in preds.items()}
    rows=[]
    for k,x in preds.items():
        m,l,h=ci(losses[k]-losses['micro'])
        md,ld,hd=ci(losses[k]-losses['post'])
        rows.append(dict(i=i,key=k,n=len(y),**metric(t,x),delta=m,lo=l,hi=h,post_delta=md,post_lo=ld,post_hi=hd))
    return rows
def run():
    train=[];test=[]
    for i in (3,1,0,2):
        tic=time.perf_counter()
        r,fit,cal=audit(i)
        train.extend(r);save('graphchallenge_bridge',train)
        print(i,round(time.perf_counter()-tic,2),[(x['key'],round(float(x['rel']),5))for x in r],flush=True)
        test.extend(held(i,fit,cal))
        if i==1:test.extend(held(4,fit,cal))
        save('graphchallenge_bridge_holdout',test)
if __name__=='__main__':run()
