"""Exploratory comparison of loss, observation correction, and precision links."""
from side_learning import *
from window_dev import physical,metrics,SETTINGS
from wave_fit import physical as coupled
import micro_corrector as mc
import soft_oracle as so
from scipy.stats import rankdata
def data(s,eps,lam,key,law='triple',total=6144):
    if key=='average':return so.generate(s,eps,lam,law,total)
    if key=='micro':return mc.generate(s,eps,lam,law,total,2,True),None,None
    if key=='physical':return coupled(s,eps,lam,law,'cpu',total),None,None
    raise KeyError(key)
def assess(y,n):
    a,b=np.split(y,2)
    auc=(rankdata(y)[len(a):].mean()-(len(b)+1)*.5)/len(a)
    raw=metrics(y,n)
    # Approximate deficit in standardized null threshold, with alternative spread in the denominator.
    z=(raw['shift']-1.645)*raw['sd']/raw['alt_sd']
    return dict(**raw,auc=auc,z=z)
def run():
    torch.set_num_threads(1)
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        t=time.perf_counter()
        y=physical(941000000+i*1000000,16384,eps,lam)
        q=batched(y,eps)
        NP=ss.projected(ss.components(y@sb.sa.BASIS,eps),eps,lam)[0]
        def consider(source,target,kind,v):
            rows.append(dict(case=name,source=source,target=target,kind=kind,**assess(v,n//4)))
        consider('raw','none','old',NP)
        consider('raw','none','fixed',sb.score(reconstruct(q),lam))
        for base in ('average','micro','physical'):
            s=944000000+i*1000000
            x,m,p=data(s,eps,lam,base)
            X=batched(x.reshape(-1,12,16),eps)
            for tag,label in [('hard',None),('measure',m),('oracle',p)]:
                if tag!='hard' and label is None:continue
                for kind in ('simple','scale','precision','linear','free','offset'):
                    model=fit(X,eps,lam,'triple',s+50000,label,kind)
                    consider(base,tag,kind,predict(q,model))
            save('side_learning_dev',rows)
            print(name,base,round(time.perf_counter()-t),flush=True)
        for u in rows:
            if u['case']==name and u['target'] in ('hard','none'):
                print(u['source'],u['kind'],*[round(float(u[k]),4) for k in ('shift','power','auc','z')],flush=True)
if __name__=='__main__':run()
