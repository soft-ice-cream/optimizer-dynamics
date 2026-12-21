"""Report all tuned confirmations and all prespecified comparisons."""
from phasefast import *
from markov_report import contrast,adjust
def readcase(k,r):
    h=load(scores(k,r))
    w=load(model(k,r))
    assert int(h['seed'])==int(w['seed'])==seed(k,r)
    assert int(h['count'])==4096
    raw=h['raw'].mean(0);safe=h['safe'].mean(0)
    gap=h['gap'].astype(float)
    assert raw.shape==safe.shape==(23,)and gap.shape==(4096,2,23)
    diff=abs(gap.mean((0,1))-(safe-safe[0])).max()
    assert diff<2.e-7 and np.isfinite(raw).all()and np.isfinite(safe).all()
    sat=h['peak']>4.
    rows=[]
    for i,tag in enumerate(h['keys']):
        if tag in w:
            q=w[tag];n=int(q['n'])
            em=tag.split('_')[1]=='em'
            c=tuneconfig(n,em)[str(q['method'])]
            assert c==(int(q['steps']),float(q['penalty']),float(q['shrink']))
            assert int(q['seed'])==seed(k,r)+30000
        rows.append(dict(group=k,r=r,key=tag,seed=seed(k,r),gain=safe[i]-safe[0],ll=safe[i],raw=raw[i],
                         raw_gain=raw[i]-raw[0],num=h['numeric'][i],raw_num=h['raw_numeric'][i],
                         sat=sat.mean(),sat_total=gap[sat,i].sum()/sat.size,unsat_mean=gap[~sat,i].mean(),
                         mass=float(h['mass']),elapsed=float(h['elapsed']),loss32=diff,clip=h['cl'][i]))
    assert len({q['key']for q in rows})==23 and rows[0]['key']=='anchor'
    return rows
def comparison(n):
    em=name(n,True,KEY);ml=name(n,False,KEY)
    comp=[(em,name(n,True,k),f'em_{k}')for k in NAMES if k!=KEY]
    comp.extend([(em,ml,'full'),(em,name(n,False,'plain'),'plain'),(em,'anchor','anchor'),(em,str(n)+'_ridge','ridge'),
        (ml,name(n,False,'plain'),'MLE_vs_plain'),(ml,name(n,False,'along_microphase'),'MLE_vs_along')])
    if n==2048:comp.extend([(em,name(8192,False,'plain'),'plain4'),(em,'8192_ridge','ridge4')])
    return comp
def report():
    raw=[];avg=[];pair=[];training=[]
    for k,r in CASES:
        raw.extend(readcase(k,r))
        training.extend(table(f'phasefast_training_{k}_{r:02d}'))
    save('phasefast_runs',raw);save('phasefast_training',training)
    for k in 'ABCD':
        v={}
        for key in dict.fromkeys(q['key']for q in raw):
            rows=[q for q in raw if q['group']==k and q['key']==key]
            assert [q['r']for q in rows]==list(range(20))
            col=lambda attr:np.asarray([q[attr]for q in rows],float)
            u=col('gain');v[key]=[u,col('raw_gain'),col('unsat_mean')]
            diff,lo,hi=ci(u)
            avg.append(dict(group=k,key=key,gain=diff,lo=lo,hi=hi,sd=u.std(ddof=1),
                raw=col('raw_gain').mean(),unsat=col('unsat_mean').mean(),sat=col('sat_total').mean(),
                num=col('num').max(),raw_num=col('raw_num').max(),clip=col('clip').mean()))
        for n in BUDGET:
            for a,b,key in comparison(n):
                d,un,uu=[u-z for u,z in zip(v[a],v[b])]
                pair.append(dict(group=k,n=n,first=a,second=b,baseline=key,**contrast(d),
                               raw_delta=un.mean(),unsat=uu.mean()))
    assert len(pair)==88
    adjust(pair)
    for v in pair:v['both']=v['result']if v['result']==v['result_sign']else 0
    save('phasefast_means',avg);save('phasefast_comparison',pair)
    for k in dict.fromkeys(v['baseline']for v in pair):
        z=[v for v in pair if v['baseline']==k]
        print(k,[v['both']for v in z],*['%.5g'%(v['delta']*1000)for v in z])
    print('worst',max(v['num']for v in avg),max(v['raw_num']for v in avg))
if __name__=='__main__':report()
