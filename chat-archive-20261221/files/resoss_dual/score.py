"""All metrics from retained paired summaries; no access to raw trajectories."""
from model import *
from metrics import exact,cvar99,mean
from evaluate import check_scales,lock,FOCUS
REPS=3000
COMPARE=['one273','repeat273','second273','difference','retuned','oldgate','tuned']
def metric(d,i,m,stage,mask):
    a,r,t,c,pts=d[('common_' if stage=='common' else '')+m][mask].T
    g=scales()[m] if stage=='deployed' else .254
    b=d['legacy_base' if m=='legacy' else 'base'][mask]
    clean=d['legacy_clean' if m=='legacy' else 'clean_base'][mask]
    x=g*(g*a-2*r)
    xc=g*(g*a-2*c)
    used=(a>0)&(g>0)
    assert np.all(used==((pts>0)&(g>0))) and np.all(x[~used]==0)
    k=int(used.sum());bad=int(np.sum(x>0))
    lo,hi=exact(bad,k)
    elo,ehi=exact(int((x<0).sum()),len(x))
    return dict(domain=i,name=m,stage=stage,n=len(x),gamma=g,trigger=int((t<H).sum()),
                active=k,active_rate=k/len(x),good=int(np.sum(x<0)),effective=np.mean(x<0),
                effective_lo=elo,effective_hi=ehi,
                material=np.mean(x<=-.01),base=b.mean(),mse=(b+x).mean(),gain_pct=-100*x.mean()/b.mean(),
                wrong_n=bad,wrong=mean(x[used]>0),wrong_lo=lo,wrong_hi=hi,cvar=cvar99(x[used]),
                max_delta=np.max(x[used],initial=-np.inf) if k else np.nan,
                mean_damage=mean(x[x>0]),energy=mean(a[used]),corrected_points=pts[used].sum()/(H*len(x)),
                first=mean(t[used]+1),clean_mse=(clean+xc).mean(),clean_gain_pct=-100*xc.mean()/clean.mean(),
                sign_floor=mean(r[a>0]<=0),sl=mean(np.maximum(x[used]-.02,0)))
def losses(d,m):
    a,r=d[m][:,:2].T
    g=scales()[m]
    return g*(g*a-2*r),a>0 if g>0 else np.zeros(len(a),bool)
def paired(d,i):
    n=len(d['base'])
    x,used=losses(d,PRIMARY)
    assert used.any()
    sel=np.flatnonzero(used)
    worst=sel[np.argsort(x[sel])[::-1]]
    worst=worst[:int(.03*len(sel))+150]
    columns=[d['base'],used*1.,(x<0)*100.,(x<=-.01)*100.,x]
    for alt in COMPARE:
        y,_=losses(d,alt)
        columns.extend([100.*(x<0)-100.*(y<0),100.*(x<=-.01)-100.*(y<=-.01),x-y])
    obs=np.stack(columns,1)
    stats=np.empty((REPS+1,obs.shape[1]))
    tail=np.empty(REPS+1)
    rng=np.random.default_rng(208111+i)
    for j in range(0,REPS+1,40):
        b=min(40,REPS+1-j)
        counts=np.stack([np.bincount(ix,minlength=n) for ix in rng.integers(n,size=(b,n))])
        if not j:counts[0]=1
        stats[j:j+b]=(counts.astype(float)@obs)/n
        total=counts[:,sel].sum(1)
        wt=counts[:,worst]
        assert np.all(100*wt.sum(1)>=total)
        mass=np.minimum(100*wt,np.maximum(0,total[:,None]-100*(wt.cumsum(1)-wt)))
        tail[j:j+b]=(mass@x[worst])/total
    def add(r,k,z):
        r[k]=z[0]
        r[k+'_lo'],r[k+'_hi']=np.quantile(z[1:],[.025,.975])
    ci=dict(domain=i,method=PRIMARY,reps=REPS)
    for k,z in [('effective_pct',stats[:,2]),('material_pct',stats[:,3]),
                ('mse',stats[:,0]+stats[:,4]),('gain_pct',-100*stats[:,4]/stats[:,0]),('cvar',tail)]:
        add(ci,k,z)
    rows=[]
    for j,alt in enumerate(COMPARE):
        k=5+j*3
        row=dict(domain=i,main=PRIMARY,control=alt,n=n,seed=208111+i,reps=REPS)
        for key,z in [('effective_pp',stats[:,k]),('material_pp',stats[:,k+1]),
                      ('mse_diff',stats[:,k+2]),('gain_pp',-100*stats[:,k+2]/stats[:,0])]:
            add(row,key,z)
        rows.append(row)
    return rows,ci
def run(save=True):
    lock();check_scales()
    tables={s:[] for s in ('summary','position','regime','matched','paired','intervals')}
    for i in range(3):
        d=dict(np.load(OUT/f'test{i}.npz'))
        masks=[('position','pos',p,d['pos']==p) for p in POS]
        masks+=[('regime','mirror',int(k),d['mirror']==k) for k in (0,1)]
        cut=d['cut']
        masks+=[('regime','cut',k,v) for k,v in [('immediate',cut==0),('early',(cut>0)&(cut<48)),
                                                      ('late',(cut>=48)&(cut<96)),('never',cut==96)]]
        for m in settings():
            row=metric(d,i,m,'deployed',slice(None))
            tables['summary'].append(row)
            if save and m in ['legacy','one273','repeat273','two273','difference','second273']:
                print(i,m,*(round(float(row[k]),6) for k in ['gamma','effective','material','mse','gain_pct','wrong','cvar']),flush=True)
            for table,label,value,mask in masks:
                tables[table].append(dict(group=label,value=value,**metric(d,i,m,'deployed',mask)))
            if m in FOCUS:
                for stage in ('fixed','common'):
                    tables['matched'].append(metric(d,i,m,stage,slice(None)))
        rows,ci=paired(d,i)
        tables['paired'].extend(rows)
        tables['intervals'].append(ci)
    if save:
        for k,rows in tables.items():write(k,rows)
    return tables
if __name__=='__main__':run()
