"""Quantify joint Gaussian response error in the independent bias sample."""
from graphchallenge_joint import *
import graphchallenge_bias as bg
def path(i):return ROOT/f'graphchallenge_joint_{i}.npz'
def study(i):
    if path(i).exists():return load(path(i))
    seed=bg.trial_seed(i)
    k,stress=CONF[i]
    cal=calibration(sample(1024,5,k,seed,stress,True))
    vals=[]
    for l in range(32):
        s=seed+5000+l*10
        B=256
        y=replay.simulate(B,2,k,s,strength=0.,stress=stress,paired=False)['real']
        full=joint(y,cal,s+5)
        mean=joint(y,cal,s+5,draw_parameters=False,draw_paths=False)
        A=np.broadcast_to(np.array([[0.,1.],[1.,0.]]),(B,2,2))
        def estimate(d,mode='joint'):
            q=d['q']if mode=='joint'else source(y,d,mode,s+5)
            plus=apply_force(y,d,q,A,DT);minus=apply_force(y,d,q,A,-DT)
            return (summaries(plus,cal)[0]-summaries(minus,cal)[0])/(2.*DT)
        rec={m:estimate(full,m)for m in ('joint','smooth','carrier')}
        rec['mean']=estimate(mean)
        vals.append(rec)
    z={k:np.stack([v[k]for v in vals])for k in vals[0]}
    np.savez(path(i),**z)
    return z
def run():
    out=[]
    for i in (3,1,0,2):
        tic=time.perf_counter()
        z=load(bg.path(i));ref=z['micro'].sum(2)
        for k,x in study(i).items():
            v=x.sum(2);d=v-ref
            m,l,h=ci(d.mean(1))
            out.append(dict(i=i,key=k,n=v.size,alpha=v.mean()/z['H'].sum(2).mean(),rel=m/ref.mean(),
                            delta=m,lo=l,hi=h,rms=np.sqrt(np.mean(d**2))))
        save('graphchallenge_joint',out)
        print(i,round(time.perf_counter()-tic,2),[(a['key'],round(float(a['rel']),6))for a in out[-4:]],flush=True)
if __name__=='__main__':run()
