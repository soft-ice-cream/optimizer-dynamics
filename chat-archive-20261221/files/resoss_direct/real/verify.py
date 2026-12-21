"""Independent checks of the real-record, trial-held-out gate experiments."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import itertools,csv,json,hashlib
ROOT=Path(__file__).resolve().parent
I=np.eye(8)
e=I[2]
names=['fir64','fir256','fir512','uniform','half_gate','legacy','free','frequency','severity','no_reward','direct']
def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def get(name):return json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))
def ok(a,b):
    if not np.allclose(a,b,atol=1.e-9,rtol=1.e-8,equal_nan=True):raise AssertionError((a,b))
def cvar(x):
    if len(x)==0:return np.nan
    q=np.quantile(x,.99,method='higher')
    return q+100*np.maximum(0.,x-q).mean()
def check_fits(models,statewise):
    pool=I[np.arange(8)!=2]
    D=np.vstack([pool,[(a+b)/2 for a,b in itertools.combinations(pool,2)],np.ones(8)/8])
    for key,fit in models.items():
        ix=np.isin(t,list(map(int,key.split('-'))))
        for side in [0,1]:
            old=np.array(fit['legacy'][side])
            use=ix&((q>=.95)==side)
            M=S[use if use.any() else ix].mean(0)+np.eye(8)*1.e-6
            assert old.min()>=0 and abs(old.sum()-1)<1.e-10
            assert ((M@old)-(old@M@old)).min()>-1.e-9
            # Exhaust the two branch dictionaries and compare optimal rewards.
            cand=e+(np.vstack([D,old])[:,None]-e)*np.linspace(.1,1.,10)[None,:,None]
            cand=cand.reshape(-1,8)
            grid=[.95,.96,.97,.98,.99,.995,.999] if side else [j/100 for j in range(10,96,5)]
            a=(q[ix][None,:]>=np.array(grid)[:,None])==bool(side)
            allow=(a.sum(1)>=30)&np.array([len(np.unique(t[ix][u]))>=3 for u in a])
            inc=(S[ix].reshape(-1,64)@np.einsum('ki,kj->kij',cand,cand).reshape(-1,64).T)-B[ix,None]
            p=a.astype(float)
            gain=-(p@inc)/B[ix].sum()
            hit=(p@(inc<0))/ix.sum()
            err=np.zeros_like(gain);tail=np.zeros_like(gain)
            subgroups=[np.ones(ix.sum(),bool)] if not statewise else [state[ix]==s for s in np.unique(state[ix])]
            for m in subgroups:
                pp=p*m
                pp=pp/np.maximum(1,pp.sum(1,keepdims=True))
                err=np.maximum(err,pp@(inc>0))
                tail=np.maximum(tail,pp@np.maximum(0.,inc-.02))
            for n in (['direct'] if statewise else names[6:]):
                mask=np.broadcast_to(allow[:,None],err.shape).copy()
                if n not in ('free','severity'):mask&=err<=.05+1.e-12
                if n not in ('free','frequency'):mask&=tail<=.0008+1.e-12
                reward=gain+(.25 if n!='no_reward' else 0)*hit
                h=fit[n][side]
                optimum=max(0.,reward[mask].max(initial=0.))
                ok(optimum,h['score'])
                if h['theta'] is None:
                    ok(h['w'],e);ok(optimum,0.)
                    continue
                r=grid.index(h['theta']);j=h['idx']
                assert mask[r,j]
                ok(h['w'],cand[j])
                ok([reward[r,j],err[r,j],tail[r,j]],[h['score'],h['risk'],h['stop']])
def act(m,f,x):
    if m=='legacy':return np.array(f['legacy'])[int(x>=.95)]
    if m=='half_gate':return I[6] if x<.5 else e
    if m in names[:4]:return [e,I[4],I[6],np.ones(8)/8][names.index(m)]
    lo,hi=f[m]
    if lo['theta'] is not None and x<lo['theta']:return np.array(lo['w'])
    if hi['theta'] is not None and x>=hi['theta']:return np.array(hi['w'])
    return e
def terms(m,ix,models):
    u=np.array([act(m,models[t[k]],q[k]) for k in ix])-e
    x=np.einsum('bi,bij,bj->b',u,S[ix],u)
    y=2*(u*S[ix,2]).sum(1)
    return x,y
def allowed(a,b,g):
    x=a>0
    if not x.any():
        assert g==0;return
    def good(z):
        sign=z*a[x]+b[x]
        return (sign>0).mean()<=.05 and cvar(sign*z)<=.10
    if g>0:assert good(g)
    if g<1.-1.e-8:assert not good(g+1.e-8)
def summaries(table,pred,post):
    for r in table:
        grp=r['group']
        key=(r['training'],r['policy']) if post else (r['scheme'],r['method'],r['policy'])
        delta,active=pred[key]
        use=np.isfinite(delta)
        if grp.startswith('t'):use&=t==int(grp[1:])
        elif grp!='all':use&=state==grp
        z=delta[use];u=active[use]
        vals=[len(z),u.sum(),u.mean(),(z<0).sum(),(z<0).mean(),(z<-.02).mean(),
              (z>0).sum(),(z[u]>0).mean() if u.any() else np.nan,cvar(z[u]),(z>.02).sum(),
              (z>.1).sum(),z.max(),B[use].mean(),(B[use]+z).mean(),-100*z.sum()/B[use].sum(),
              -100*z.sum()/B[use][u].sum() if u.any() else np.nan]
        ok([float(r[k]) for k in list(r)[-16:]],vals)
def folds(info,separate):
    cals={(r['scheme'],r['method'],int(r['fold'])):r for r in read('calibration')}
    state_cals={(r['training'],int(r['fold'])):r for r in read('state_calibration')}
    pred={};post={}
    for plan in info['plans']:
        scheme=plan['scheme'];outer=scheme=='outer'
        test=set(plan['test'])
        train=set(map(int,plan['train'].split('-')))
        cal=set(map(int,plan['inner']))
        assert train.isdisjoint(test) and cal.isdisjoint(test)
        if outer:assert cal==train and len(train)==16 and len(test)==1
        else:assert train.isdisjoint(cal) and len(train)==5 and len(cal)==5 and len(test)==7
        for j,ids in plan['inner'].items():
            assert set(map(int,ids.split('-')))==train-{int(j)}
        fold=min(test) if outer else 0
        hold=np.flatnonzero(np.isin(t,list(test)))
        cix=np.flatnonzero(np.isin(t,list(cal)))
        for training,ml in [('pooled',info['models']),('separate',separate)]:
            if training=='separate' and not outer:continue
            fine={int(j):ml[k] for j,k in plan['inner'].items()}
            testfit={int(j):ml[plan['train']] for j in test}
            for m in names if training=='pooled' else ['direct']:
                a,b=terms(m,cix,fine);x,y=terms(m,hold,testfit)
                def save(dst,key,g):
                    if key not in dst:dst[key]=(np.full(len(t),np.nan),np.zeros(len(t),bool))
                    dst[key][0][hold]=g*(g*x+y);dst[key][1][hold]=(x>0)&(g>0)
                if training=='pooled':
                    g=float(cals[scheme,m,fold]['gamma'])
                    allowed(a,b,g)
                    save(pred,(scheme,m,'raw'),1.)
                    save(pred,(scheme,m,'calibrated'),g)
                if m=='direct' and outer:
                    cc=state_cals[training,fold]
                    allowed(a,b,float(cc['pooled']))
                    for st in ('Baseline','Damaged'):
                        mask=state[cix]==st
                        allowed(a[mask],b[mask],float(cc[st]))
                    ok(float(cc['separate']),min(float(cc['Baseline']),float(cc['Damaged'])))
                    for pol in ['raw','pooled','separate']:
                        save(post,(training,pol),1. if pol=='raw' else float(cc[pol]))
    for file,table in [('windows',pred),('state_windows',post)]:
        idx={(r,h):i for i,(r,h) in enumerate(zip(t,d['end']))}
        for row in read(file):
            j=idx[int(row['trial']),int(row['offset'])]
            if file=='windows':
                for policy,field in [('raw','raw_delta'),('calibrated','scaled_delta')]:
                    ok(float(row[field]),table[row['scheme'],row['method'],policy][0][j])
            else:ok(float(row['delta']),table[row['training'],row['policy']][0][j])
    summaries(read('summary'),pred,False)
    summaries(read('state_summary'),post,True)
if __name__=='__main__':
    for name,h in [('statistics.npz','b9a94d8c2f7756a33357ae6cdfc2b6960fe4d3d0d1622caed0c5ff83c0a49b57'),
                   ('ranges.json','79ca3099d89311917a0e79e224f229bf724805d99e093a4dfe5e476f98988c99')]:
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    with np.load(ROOT/'statistics.npz') as f:d=dict(f)
    t=d['trial'];q=np.abs(d['corr']);S=d['S'];B=S[:,2,2]
    meta=get('ranges');state=np.array([meta[str(i)]['info']['state'] for i in t])
    assert len(t)==306 and np.all(np.unique(t,return_counts=True)[1]==18)
    assert np.linalg.eigvalsh(S).min()>0
    info=get('models');sep=get('state_models')
    with threadpool_limits(limits=1):
        check_fits(info['models'],False)
        check_fits(sep,True)
        folds(info,sep)
    print('PASS 17 trials, 306 windows, 307 fitted models, all grid optima, trial isolation, activation, calibration and conditional risk tables.')
