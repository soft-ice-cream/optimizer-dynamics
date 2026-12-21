"""Fixed action rule. Select action before examining replayed outcomes."""
from forecast import *
METHODS=('keep','off','linear','phase','sde','oracle')
MEAS=('energy','spike','ce','acc')
def choose(w,n):
    raw=read()
    rows=[]
    for z in raw:
        r,m,k=[int(z[key]) for key in ('r','m','k')]
        if r%n!=w:continue
        with np.load(OUT/f'state_{r}_{m}_{k}.npz')as f:state=dict(f)
        state['v']=state['v']-state['u']*(state['u']@state['v'])
        est=predict(state,baseline_limit=z['limit'])
        assert abs(est['v'])<1e-10
        obs=dict(r=r,m=m,k=k)
        obs.update({key:z[key]-est[key]for key in KEYS})
        rows.append(obs)
    save(f'choice_{w}',rows)
def get(r,m,k,z):
    out={}
    with np.load(OUT/f'act_{r}_{m}_{k}.npz')as d:
        for name in ['keep','off']:
            l=d[name+'_loss'].astype(float)
            x=z['x0']+d[name+'_shift'].astype(float)
            a=1+z['beta']-z['lam']*z['eta']
            E=x[1:]**2-a*x[1:]*x[:-1]+z['beta']*x[:-1]**2
            out[name]=dict(energy=(E.max(0)>z['limit']).mean(),spike=(l[1:].max(0)>l[0]*1.10).mean(),
                          ce=d[name+'_ce'].mean(dtype=float),acc=d[name+'_acc'].mean(dtype=float))
    assert out['keep']['energy']==z['actual']and out['keep']['spike']==z['p_loss']
    return out
def report():
    raw=read()
    rows=[];dat={}
    for i in range(4):
        with (OUT/f'choice_{i}.csv').open(encoding='utf8')as f:
            for a in csv.DictReader(f):
                dat[int(a['r']),int(a['m']),int(a['k'])]={k:float(a[k])for k in KEYS}
    assert len(dat)==108
    for z in raw:
        r,m,k=[int(z[key])for key in ('r','m','k')]
        choices=dat[r,m,k]
        control={key:choices[key]>=.05 for key in METHODS[2:-1]}
        val=get(r,m,k,z)
        control.update(keep=False,off=True,oracle=val['off']['ce']<val['keep']['ce'])
        for key in METHODS:
            act=int(control[key])
            item=val['off' if act else 'keep']
            diff={'delta_'+a:item[a]-val['keep'][a]for a in MEAS}
            rows.append(dict(r=r,m=m,k=k,policy=key,reset=act,**item,**diff))
    save('actions',rows)
    items=[]
    for m in [-1,0,1,2]:
        for key in METHODS:
            q=[a for a in rows if a['policy']==key and (m<0 or a['m']==m)]
            a=dict(m=m,policy=key,count=len(q),resets=sum(x['reset']for x in q))
            for j in MEAS:
                a[j]=np.mean([x[j]for x in q])
                means=[np.mean([x['delta_'+j] for x in q if x['r']==r])for r in range(R)]
                a.update({j+'_'+k:v for k,v in ci(means).items()})
            items.append(a)
            if m==-1:print(key,a['resets'],*[f'{k}={a[k]:.6f}'for k in MEAS])
            if m==-1:
                print('difference',*[str(tuple(round(float(a[j+'_'+q]),6)for q in ('mean','low','high')))for j in MEAS])
    save('decision_summary',items)
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:choose(*map(int,sys.argv[1:]))
