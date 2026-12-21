"""Summaries from archived per-trajectory sufficient statistics. No work/ needed."""
from freeze import *
from starts import RULES
from score import cvar99,exact
from scipy.stats import binomtest
def mean(x):return x.mean() if x.size else np.nan
def trial(pack,r,name,g,domain,stage,mask=None):
    a,b,bh,bc,pts=pack[r+'__'+name].T
    if mask is None:mask=np.ones(len(a),bool)
    sel=(pack[r]<96)&mask
    used=(a>0)&(g>0)&mask
    n=int(mask.sum())
    assert not np.any(used&~sel)
    base=pack['base']
    x=g*(g*a-2*b)
    bad=((x>0)&used).sum()
    lo,hi=exact(bad,used.sum())
    selected=int(sel.sum())
    def pct(x):return x.sum()/n
    den=np.sqrt(np.maximum(a,1e-300))
    norm=pack[r+'__old'][:,0]
    matched=g*(g*norm-2*b/den*np.sqrt(norm))
    matched[a<=0]=0.
    return dict(domain=domain,rule=r,stage=stage,method=name,gamma=g,n=n,trigger=selected,active=used.sum(),
        zeros=int((sel&(a==0)).sum()),floor_n=int(((b<=0)&sel).sum()),floor=mean(b[sel]<=0),
        wrong_n=bad,wrong=mean(x[used]>0),wrong_lo=lo,wrong_hi=hi,cvar=cvar99(x[used]),
        effective=pct((x<0)&mask),material=pct((x<=-.01)&mask),base=mean(base[mask]),
        mse=mean((base+x)[mask]),gain_pct=-100*x[mask].mean()/base[mask].mean(),
        power=mean(a[sel]),power50=np.median(a[sel]) if selected else np.nan,
        power90=np.quantile(a[sel],.9) if selected else np.nan,
        margin=mean((b/den)[sel]),points=mean(pts[sel]),same_norm_wrong=mean(matched[used]>0),
        same_norm_gain_pct=-100*matched[mask].mean()/base[mask].mean(),
        clean_mse=mean((pack['clean_base']+g*(g*a-2*bc))[mask]),
        pooled_mse=mean((pack['pooled']+g*(g*a-2*bh))[mask]),
        pooled_wrong=mean((g*a-2*bh)[used]>0),pooled_cvar=cvar99((g*(g*a-2*bh))[used]))
def paired(p,domain,reps=3000):
    n=len(p['base'])
    sel=p['main']<H
    na=int(sel.sum())
    vals=[];tests=[]
    g=.254
    for m in [PRIMARY,*CONTROLS,'angle273']:
        a,b=p['main__'+m][sel,:2].T
        assert (a>0).all()
        x=g*(g*a-2*b)
        vals.extend([(b<=0)*100.,(x>0)*100.,(x<=-.01)*100.,x])
    val=np.column_stack(vals)
    rng=np.random.default_rng(207091+domain)
    # Exact empirical bootstrap: draw the number of selected rows, then their joint indices.
    totals=np.r_[na,rng.binomial(n,na/n,reps)]
    out=np.empty((len(totals),val.shape[1]))
    out[0]=val.sum(0)
    for j in range(1,reps+1,64):
        counts=np.stack([np.bincount(rng.integers(na,size=size),minlength=na) for size in totals[j:j+64]])
        out[j:j+len(counts)]=counts@val
    out=out.reshape(reps+1,-1,4)
    out[:,:,:2]/=totals[:,None,None]
    out[:,:,2:]/=n
    for k,m in enumerate([*CONTROLS,'angle273'],1):
        a=val[:,0]>0;b=val[:,k*4]>0
        fixed=int((b&~a).sum());introduced=int((a&~b).sum())
        prob=binomtest(fixed,fixed+introduced,.5,alternative='greater').pvalue if fixed+introduced else 1.
        row=dict(domain=domain,control=m,corrected=fixed,introduced=introduced,p=prob,holm_p=np.nan)
        for j,key in enumerate(('floor_pp','wrong_pp','material_pp','mse_diff')):
            v=out[:,0,j]-out[:,k,j]
            row[key]=v[0];row[key+'_lo'],row[key+'_hi']=np.quantile(v[1:],[.025,.975])
        tests.append(row)
    return tests
def run(save=True):
    check()
    ss=json.loads((OUT/'scales.json').read_text())
    rows=[];bypos=[];diff=[];hist=[];subset=[]
    for i in range(3):
        p=dict(np.load(OUT/f'test{i}.npz'))
        for r,(gain,g) in RULES.items():
            for m in METHODS:
                if r+'__'+m not in p:continue
                row=trial(p,r,m,g,i,'fixed')
                rows.append(row)
                if r=='main':
                    rows.append(trial(p,r,m,ss[m],i,'cal'))
                    if m in ['old','mse273','tail273',PRIMARY]:
                        mask=np.arange(len(p['base']))<4096
                        subset.append(trial(p,r,m,g,i,'fixed',mask))
                        for pos in POS:
                            bypos.append(dict(pos=pos,**trial(p,r,m,g,i,'fixed',p['pos']==pos)))
        diff.extend(paired(p,i))
        a,b,br=p['main__'+PRIMARY][:,:3].T
        for name,x in [('old_history',p['base']),('pooled',p['pooled']),('bypos',p['bypos']),
                       ('primary',p['base']+.254*(.254*a-2*b)),
                       ('pooled_plus_d',p['pooled']+.254*(.254*a-2*br))]:
            ref=p['base']+.254*(.254*a-2*b)
            v=ref-x
            se=v.std(ddof=1)/np.sqrt(len(v))
            hist.append(dict(domain=i,method=name,n=len(x),mse=x.mean(),primary_minus_mse=v.mean(),
                             paired_normal_lo=v.mean()-1.96*se,paired_normal_hi=v.mean()+1.96*se))
    items=sorted([r for r in diff if r['control'] in CONTROLS and r['domain']<2],key=lambda v:v['p'])
    highest=0.
    for j,r in enumerate(items):
        highest=max(highest,min(1.,(len(items)-j)*r['p']))
        r['holm_p']=highest
    tables=dict(summary=rows,by_position=bypos,paired=diff,history_test=hist,physics_subset=subset)
    if save:
        for k,v in tables.items():write(k,v)
    return tables
if __name__=='__main__':
    t=run()
    for r in t['summary']:
        if r['stage']=='fixed' and r['rule']=='main':
            print(r['domain'],r['method'],*(round(float(r[k]),5) for k in ('floor','wrong','cvar','material','gain_pct','power','mse')))
