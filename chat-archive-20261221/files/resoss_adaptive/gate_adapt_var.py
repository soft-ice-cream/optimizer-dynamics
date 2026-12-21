"""Fresh fixed-logit checks. Every batch of eight conditions is independent."""
from gate_variance import *
def fresh(k,r):
    name=f'gateadapt_var_{k}_{r:02d}'
    if (ROOT/(name+'.csv')).exists():return
    s=4060000000+DEVICES.index(k)*1000000+r*40000
    z,t=conditions(8,s)
    out=[]
    for j in range(len(z)):
        q=s+10+j*4000
        for v in analyze(z[j:j+1],t[j:j+1],DESIGN[k],q,512,True):
            h=v['h']
            c=(8./9.)/(1.+h)
            def corrected(u,d='slow'):
                return v['raw']-2.*u*v[d+'_cross']+u*u*v[d+'_cv']
            assert abs(corrected(1.)-v['slow_iid'])<1.e-10
            assert abs(corrected(1.,'slow_coupled')-v['slow_coupled'])<1.e-10
            a=dict(group=k,r=r,case=j,seed=q,start=v['prior'],h=h,c=c,
                raw=v['raw'],unit=v['slow_iid'],constant=corrected(8./9.),anti=v['anti'],
                adapt=corrected(c),strat=corrected(c,'slow_coupled'),coupling=v['slow_cross'],
                control=v['slow_cv'],signal=v['signal'],sat=v['sat'])
            assert a['adapt']>=-1.e-12 and a['strat']>=-1.e-12
            out.append(a)
    save(name,out)
def report():
    a=[]
    for k,r in SETUP:
        a.extend(table(f'gateadapt_var_{k}_{r:02d}'))
    assert len(a)==4160 and len(set(x['seed']for x in a))==2080
    save('gateadapt_var_records',a)
    out=[];contrasts=[];separate=[]
    for typ in ('constant','physical'):
        d={(k,r):[v for v in a if v['group']==k and v['start']==typ and int(v['r'])==r]for k,r in SETUP}
        for name,keys in [('old',GROUPS),('new',FUTURE)]+[(k,[k])for k in DEVICES]:
            Z={h:np.array([np.mean([float(x[h]) for k in keys for x in d[k,r]]) for r in range(20)])
              for h in ('raw','unit','constant','anti','adapt','strat','signal','sat')}
            g=Z['raw'].mean()
            y=dict(group=name,start=typ,var=g,**{k:float(v.mean()/g if g>0. else np.nan) for k,v in Z.items() if k not in ('signal','sat')})
            out.append(y)
            for u,v in [('adapt','raw'),('adapt','unit'),('adapt','constant'),('adapt','anti'),('strat','adapt')]:
                row=dict(group=name,start=typ,first=u,second=v,**contrast(Z[v]-Z[u]),ratio=Z[u].mean()/Z[v].mean() if Z[v].mean()>0. else np.nan)
                (contrasts if name in ('old','new')else separate).append(row)
            print(typ,name,*['%.5f'%y[h]for h in ('var','unit','constant','anti','adapt','strat')])
    assert len(contrasts)==20
    for dat,tag0 in [(contrasts,'primary'),(separate,'groups')]:
        adjust(dat)
        for v in dat:
            v['both']=v['result']if v['result']==v['result_sign']else 0
        print(tag0,[sum(b['both']==j for b in dat)for j in (1,-1,0)])
        save('gateadapt_var_'+tag0,dat)
    save('gateadapt_var_means',out)
def run(worker,total):
    t=time.perf_counter()
    for i,(k,r)in enumerate(SETUP):
        if i%total==worker:
            fresh(k,r)
            print(k,r,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:run(*map(int,sys.argv[1:]))
    else:report()
