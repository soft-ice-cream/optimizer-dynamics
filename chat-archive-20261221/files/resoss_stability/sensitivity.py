"""Exploratory extension after observing lower-grid hits. Independent files."""
import control as c
from control import *
def run_ext(key):
    with np.load(OUT/f'pref_{key}.npz')as d,np.load(OUT/f'proj_{key}.npz')as basis,np.load(OUT/f'paths_{key}.npz') as orig:
        task,r,phase=map(int,key.split('_'))
        x,y=ten(d['x']),ten(d['y'])
        proj={k:ten(basis[k])for k in METHODS if k not in ('shared','gain')}
        proj.update(gain=proj['joint'],shared=proj['joint'],curvgain=proj['curv'],stop=proj['curv'])
        pars=[ten(d[k])[None]for k in ('U','V','a','b')]
        grid=c.STEP
        c.STEP=np.r_[0.,2.**np.arange(-16,-10,.5)]
        new=configs()
        for a in np.r_[c.STEP,grid]:
            new.extend(('curvgain',a,.5,.5,b,v)for b,v in ((.5,.1),(.1,.5)))
        c.STEP=grid
        new.append(('stop',0.,0.,0.,0.,0.))
        valid=evaluate(task,pars,x,y,ten(d['xv'])[None],ten(d['yv'])[None],proj,ten(orig['seq'],torch.long),new)
        scores=np.vstack([orig['valid'],valid])
        val=np.where(np.isfinite(scores),scores,np.inf).mean(1)
        cases=configs()+new
        pick=[]
        for name in (*METHODS,'curvgain','stop'):
            ids=np.array([j for j,item in enumerate(cases)if item[0]==name])
            pick.append(ids[val[ids].argmin()])
        selected=[cases[k]for k in pick]
        xt,yt=ten(d['xt'])[None],ten(d['yt'])[None]
        test=evaluate(task,pars,x,y,xt,yt,proj,ten(orig['testseq'],torch.long),selected)
        assert np.isfinite(test).all()
        rows=[]
        for j,q,t in zip(pick,selected,test):
            name,a,b,p,u,v=q
            rows.append(dict(task=task,r=r,phase=phase,method=name,alpha=a,bout=b,bin=p,go=u,gi=v,
                             val=val[j],test=t.mean(),freeze=int(val[pick[-1]]<=val[j]),
                             chosen=t.mean()if val[j]<val[pick[-1]]else test[-1].mean()))
        np.savez(OUT/f'extra_{key}.npz',valid=valid,test=test,pick=pick)
        return rows
if __name__=='__main__':
    rows=[]
    for r in range(100,112):
        for task in range(3):
            for phase in (0,1):
                rows.extend(run_ext(f'{task}_{r}_{phase}'))
        print(r,flush=True)
    save(OUT/'sensitivity.csv',rows)
