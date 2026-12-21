"""Aggregate downstream and unseen-design comparisons at the refit level."""
from gate_adaptive import *
METS=['density','logp','accuracy','neg_brier']
def types():
    return dict(original=(BUDGET,MAIN,PRIMARY),pool=(SIZES,TARGET,CONTROLS),
                adaptive=(SIZES,RESMAIN,RESCONTROL))
def summarize_one(k,r,q,p):
    a,b,Y,j,h=datasets(k,r)
    data=[]
    def store(method,n,model,L,U):
        assert L.shape==U.shape==(len(Y),len(model))
        assert np.isfinite(L).all()and np.isfinite(U).all()
        ll=guarded(L,Y);la=guarded(U,Y)
        out=metrics(ll,la)
        assert np.isfinite(out['logp']).all()
        assert abs(np.exp(out['logp'])+np.sqrt(-out['neg_brier'])-1.).max()<1.e-9
        m=dict(density=ll,**out,unguarded=L,rawp=-np.logaddexp(0.,U-L))
        for f in range(2):
            x=j==f;z=np.isclose(h,.1+.1*f)
            m['axis'+str(f)]=out['logp'][x,:]
            m['space'+str(f)]=out['logp'][z,:]
        mean={key:value.mean(0)for key,value in m.items()}
        for i,v in enumerate(model):
            data.append(dict(group=k,r=r,source=source(k,r),mode=method,n=n,key=v,
                        **{y:t[i]for y,t in mean.items()}))
    if k in GROUPS:
        w=load(modelpath(k,r))
        sa,L=prediction(a,w);sb,U=prediction(b,w)
        assert sa==sb and int(w['s'])==source(k,r)
        extra=load(scorespath(k,r))
        assert list(extra['keys'])==sa and abs(guarded(L,Y)-extra['ll']).max()<1.e-8
        for n in BUDGET:
            names=[MAIN]+PRIMARY
            sel=[sa.index(key(n,j))for j in names]
            store('original',n,names,L[:,sel],U[:,sel])
    for n in SIZES:
        for method,func,args in [('pool',classify,(q,)),('adaptive',compare_adapt,(q,p))]:
            names,L=func(a,n,*args)
            ks,U=func(b,n,*args)
            assert names==ks
            store(method,n,names,L,U)
    return data
def report():
    check();verify()
    results=[]
    assert len(set(source(k,r) for k,r in SETUP))==len(SETUP)==260
    t=time.perf_counter()
    for r in range(20):
        q=load(poolpath(r));p=load(adapt_path(r))
        for k in DEVICES:
            v=summarize_one(k,r,q,p)
            results.extend(v)
        if r%5==4:print('checked',r,round(time.perf_counter()-t,1),flush=True)
    assert len(results)==(14*3*7+2*(15+13)*13)*20
    save('gatetrans_runs',results)
    summary=[];d0=[];strata=[];extras=[]
    D={(a['mode'],a['n'],a['group'],a['r'],a['key']):a for a in results}
    assert len(D)==len(results)
    flds=METS+['unguarded','rawp','axis0','axis1','space0','space1']
    for mode,(budgets,target,other)in types().items():
        subsets=[('old',GROUPS)]+[(k,[k])for k in GROUPS]
        if mode!='original':subsets+=[('new','QRST'),('boundary','UV')]+[(k,[k])for k in FUTURE]
        for n in budgets:
            for grp,keys in subsets:
                A={}
                for name in [target]+other:
                    B=np.array([[[D[mode,n,k,r,name][f] for f in flds]for r in range(20)]for k in keys]).mean(0)
                    assert B.shape==(20,len(flds)) and np.isfinite(B).all()
                    A[name]=B
                    summary.append(dict(mode=mode,n=n,group=grp,key=name,**dict(zip(flds,B.mean(0)))))
                for q in other:
                    b=A[target]-A[q]
                    for j,field in enumerate(METS):
                        row=dict(mode=mode,n=n,group=grp,first=target,second=q,metric=field,**contrast(b[:,j]))
                        if mode=='original'and grp=='old'and field!='density':
                            d0.append(row)
                        elif mode!='original'and grp=='new'and field in ('density','logp'):
                            d0.append(row)
                        elif grp in DEVICES:
                            strata.append(row)
                        else:extras.append(row)
    save('gatetrans_means',summary)
    for tag0,mode,fields,expected in [('binary','original',['logp'],39),('accuracy','original',['accuracy'],39),
                  ('brier','original',['neg_brier'],39),('pool','pool',['density','logp'],56),
                  ('adapt','adaptive',['density','logp'],48)]:
        v=[b for b in d0 if b['mode']==mode and b['metric']in fields]
        assert len(v)==expected
        adjust(v)
        for a in v:a['both']=a['result'] if a['result']==a['result_sign']else 0
        print(tag0,[sum(u['both']==j for u in v)for j in (1,-1,0)])
        if tag0 in ('binary','pool','adapt'):
            for w in types()[mode][2]:
                a=[z for z in v if z['second']==w]
                print(w,*['%.5f/%d'%(1.e3*q['delta'],q['both']) for q in a])
        save('gatetrans_'+tag0,v)
    for a in strata:
        a['family']='secondary'
    adjust(strata)
    for a in strata:a['both']=a['result'] if a['result']==a['result_sign']else 0
    save('gatetrans_groups',strata)
    save('gatetrans_descriptive',extras)
if __name__=='__main__':report()
