"""Independent retraining is the unit. Reload score blocks and check CSVs."""
from phaseform import *
from markov_report import contrast,adjust
def name(n,k):return f'{n}_{k}' if k!='anchor'else k
def f(x):return np.asarray(x,float)
def grouped(q,w,sub):
    return f([float(v[w])for v in q if all(str(v[k])==str(a)for k,a in sub.items())])
def read_case(k,r):
    h=load(results(k,r))
    s=seed(k,r)
    assert int(h['seed'])==s
    keys=list(h['keys'])
    data=table(f'phaseform_test_{k}_{r:02d}')
    assert [row['key']for row in data]==keys
    assert len(keys)==19 and h['gap'].shape==(HOLD,2,len(keys))
    assert np.isfinite(h['gap']).all()and len(set(keys))==len(keys)
    assert np.array_equal(h['gap'][:,:,0],np.zeros((HOLD,2)))
    for nm in ('raw','safe'):
        assert np.isfinite(h[nm]).all()and h[nm].shape==(64,len(keys))
    raw=h['raw'].mean(0);safe=h['safe'].mean(0)
    delta=safe-safe[0]
    diff=abs(h['gap'].astype(float).mean((0,1))-delta).max()
    assert diff<2.e-7
    sat=(h['peak']>4.)
    g=h['gap'].astype(float)
    for j,row in enumerate(data):
        u=g[:,:,j]
        err=max(abs(float(row['gain'])-delta[j]),abs(float(row['ll'])-safe[j]),
            abs(float(row['raw'])-raw[j]),abs(float(row['raw_gain'])-(raw[j]-raw[0])),
            abs(float(row['sat'])-sat.mean()),abs(float(row['clip'])-h['clip'][:,j].mean()))
        assert err<1.e-9
        assert int(row['seed'])==s and int(row['n'])==HOLD and int(row['rep'])==2
        row.update(plain_count=int((~sat).sum()),sat_count=int(sat.sum()),unsat_total=u[~sat].sum(),
                   sat_total=u[sat].sum(),negative=(u<0.).mean(),median=np.median(u),
                   tail=np.quantile(u,.005),lower=u.min(),upper=u.max(),check=err,loss32=diff,
                   elapsed=float(h['seconds']))
    train=table(f'phaseform_train_{k}_{r:02d}')
    inputs=table(f'phaseform_gen_{k}_{r:02d}')
    assert max(float(q['export'])for q in train)<2.e-4
    assert all(int(q['s'])==s for q in train+inputs)
    return data,train,inputs
def main():
    raw=[];tr=[];gen=[];seeds=set()
    for k,r in CASES:
        h,t,g=read_case(k,r)
        for a in (seed(k,r),seed(k,r)+15000,seed(k,r)+30000):
            assert a not in seeds;seeds.add(a)
        raw.extend(h);tr.extend(t);gen.extend(g)
    save('phaseform_runs',raw);save('phaseform_training',tr);save('phaseform_designs',gen)
    means=[];testing=[];supp=[];bycase={}
    for k,d in DESIGNS.items():
        rows=[u for u in raw if u['group']==k]
        vals={};un={};sat={};no={};rawvals={}
        for key in dict.fromkeys(u['key']for u in rows):
            sel=[x for x in rows if x['key']==key]
            assert [int(u['r'])for u in sel]==list(range(R))
            val=lambda f1:f([u[f1]for u in sel])
            y=val('gain');w=val('raw_gain')
            vals[key]=y;un[key]=val('unsat_total');sat[key]=val('sat_total');no[key]=val('plain_count')
            rawvals[key]=w
            mu,lo,hi=ci(y)
            means.append(dict(group=k,m=d.m,K=d.K,tau=d.tau,nu=d.nu,heat=d.heat,key=key,
                gain=mu,lo=lo,hi=hi,gain_sd=y.std(ddof=1),ll=val('ll').mean(),raw_gain=w.mean(),raw=val('raw').mean(),
                clip=val('clip').mean(),below=val('negative').mean(),num=val('numerical').max(),num_raw=val('numeric_raw').max(),
                sat_frac=val('sat').mean(),unsat_gain=un[key].sum()/no[key].sum(),
                sat_gain=sat[key].sum()/val('sat_count').sum()if val('sat_count').sum()else '',
                sat_contribution=sat[key].sum()/(R*2*HOLD),min_gain=y.min(),max_gain=y.max()))
        family=testing if k in 'ABCD'else supp
        def compare(n,q,h,budget):
            A=name(n,MAIN);B=name(budget,q)
            z=vals[A]-vals[B]
            # q='plain4' denotes a larger-data comparison in the output only.
            delta=contrast(z)
            rawshift=rawvals[A]-rawvals[B]
            z0=(un[A]-un[B])/no[A]
            return dict(group=k,n=n,first=A,second=B,baseline=h,**delta,
                     ratio=np.exp(z.mean()),raw_delta=rawshift.mean(),unclipped_lo=ci(rawshift)[1],
                     unsat=z0.mean(),unsat_lo=ci(z0)[1],unsat_hi=ci(z0)[2],
                     sat_contrib=(sat[A]-sat[B]).mean()/(2.*HOLD))
        for n in BUDGET:
            for q in TESTS:
                family.append(compare(n,q,q,n))
            row=compare(n,'project_microphase','project_microphase',n)
            if k in 'ABCD':bycase[(k,n)]=row
            else:family.append(row)
        family.append(compare(2048,'plain','plain4',8192))
    assert len(testing)==60 and len(supp)==68
    save('phaseform_means',means)
    for name1,h in [('main',testing),('secondary',supp)]:
        adjust(h)
        for u in h:
            u['both']=u['result']if u['result']==u['result_sign']else 0
        save('phaseform_'+name1,h)
        for key in dict.fromkeys(row['baseline']for row in h):
            a=[r for r in h if r['baseline']==key]
            print(name1,key,[r['both']for r in a],*['%.4g'%r['delta']for r in a])
    save('phaseform_descriptive',list(bycase.values()))
    for k in DESIGNS:
        print(k,*[f"{q['key']}={1000*q['gain']:.3f}"for q in means if q['group']==k and q['key'].endswith('clock_microphase')])
    print('max discrepancy',max(q['num']for q in means),max(q['num_raw']for q in means))
if __name__=='__main__':main()
