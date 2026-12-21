"""Paired fixed-initialization evaluation. Random unit is the test batch."""
from curve_teach_fit import *
REFS=['peak','n21','n81']
TESTS=([( 'field',k) for k in ('real','first','square','field_raw','field_drop','field_polar',*REFS)]
       +[('field_polar','field_wrong')]
       +[('real',k)for k in ('real_raw','real_drop','real_polar','peak')])
assert len(TESTS)==14 and len(set(TESTS))==14
ALL=TAGS+REFS

def model_set():
    rows=[];models={}
    for n in BUDGETS:
        for k in TAGS:
            for j in range(N_INIT):
                u=load(teach_path(k,n,j))
                assert str(u['tag'])==k and int(u['n'])==n and int(u['seed'])==S0+1000*j
                models[n,k,j]=u
                rows.append(dict(n=n,tag=k,j=j,**{v:u[v].item()for v in
                  ('seed','steps','warn','train_time','dims','check')}))
    save('curve_teach_models',rows)
    return models

def prob(rows):
    adjust(rows)
    for q in rows:q['both']=q['result'] if q['result']==q['result_sign'] else 0
    print(len(rows),[sum(r['both']==j for r in rows)for j in (1,-1,0)],flush=True)
def testing():
    models=model_set();peak=price_models()['peak']
    rows=[];seeds=set()
    num=20;groups=list(EXTRA_TEST)
    data=np.empty((len(BUDGETS),len(ALL),len(groups),num,N_INIT,BATCH))
    ix=np.arange(BATCH)
    for h,k in enumerate(groups):
        for r in range(num):
            b=load(hold_file(k,r))
            s=newseed(k,r)
            assert str(b['k'])==k and int(b['r'])==r and int(b['seed'])==s and s not in seeds
            seeds.add(s)
            assert b['error'].shape==(BATCH,5) and np.isfinite(b['error']).all()
            refs={'peak':choose(b,'peak',peak),'n21':np.ones(BATCH,int),'n81':np.full(BATCH,3,int)}
            sat=b['sat']>4.
            for a,tag in enumerate(ALL):
                if tag in TAGS:X=teach_inputs(b,tag)
                for i,n in enumerate(BUDGETS):
                    for j in range(N_INIT if tag in TAGS else 1):
                        f=refs[tag] if tag in REFS else teach_assign(X,models[n,tag,j])
                        assert LEVELS[f].sum()==(81 if tag=='n81' else 21)*BATCH
                        g=b['error'][ix,f]
                        if tag in REFS:data[i,a,h,r]=g
                        else:data[i,a,h,r,j]=g
                        u=abs(g)
                        rows.append(dict(group=k,r=r,n=n,tag=tag,j=j if tag in TAGS else -1,mae=u.mean(),
                              sq=np.mean(g*g),bias=g.mean(),maximum=u.max(),above=(u>.01).mean(),
                              above1=(u>.001).mean(),bad=(u>.1).mean(),sat=sat.mean(),
                              sat_err=u[sat].sum()/BATCH,other_err=u[~sat].sum()/BATCH,
                              **{'M'+str(m):v for m,v in zip(LEVELS,np.bincount(f,minlength=5))}))
        print(k,len(rows),flush=True)
    assert len(rows)==9280 and np.isfinite(data).all()
    save('curve_teach_runs',rows)
    means=[];cs=[];sub=[];inits=[]
    for i,n in enumerate(BUDGETS):
        for g in ['new']+groups:
            batch=[]
            for a,tag in enumerate(ALL):
                q=data[i,a]
                if g!='new':q=q[[groups.index(g)]]
                x=abs(q)
                z=x.mean(axis=(0,2,3))
                batch.append(z)
                means.append(dict(n=n,group=g,tag=tag,mae=z.mean(),bias=q.mean(),sd=z.std(ddof=1),
                              rmse=np.mean(x*x)**.5,median=np.median(x),p95=np.quantile(x,.95),
                              p99=np.quantile(x,.99),p999=np.quantile(x,.999),maximum=x.max(),
                              above=(x>.01).mean(),above1=(x>.001).mean(),bad=(x>.1).mean()))
                for j in range(N_INIT if tag in TAGS else 1):
                    b=x[:,:,j,:]
                    inits.append(dict(n=n,group=g,tag=tag,j=j if tag in TAGS else -1,
                        mae=b.mean(),maximum=b.max(),above=(b>.01).mean(),bad=(b>.1).mean()))
            for first,second in TESTS:
                a,b=batch[ALL.index(first)],batch[ALL.index(second)]
                (cs if g=='new' else sub).append(dict(n=n,group=g,first=first,second=second,
                                      **contrast(b-a),ratio=a.mean()/b.mean()))
    assert len(cs)==28 and len(sub)==112
    prob(cs);prob(sub)
    for name,a in [('means',means),('primary',cs),('groups',sub),('starts',inits)]:
        save('curve_teach_'+name,a)
    for h in cs:
        print(h['n'],h['first'],h['second'],int(h['both']),'%.3f'%h['ratio'],h['wins'],h['losses'])
if __name__=='__main__':testing()
