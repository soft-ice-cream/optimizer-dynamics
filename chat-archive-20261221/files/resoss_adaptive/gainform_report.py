"""Double-check the stored score blocks, then compare at the retraining unit."""
from gainform import *
from markov_report import contrast,adjust
def audit(m,r):
    h=load(scfile(m,r));s=seed(m,r)
    rows=table(f'gainform_test_{m}_{r:02d}')
    K=list(h['keys'])
    assert int(h['seed'])==s and K==[u['key']for u in rows]
    assert len(K)==19 and len(set(K))==len(K)
    t=h['t']
    y=h['gains'].mean(0)
    assert t.shape==(8192,2) and np.max(abs(t))<=AMP
    loss32=np.max(abs(h['gap'].astype(float).mean(0)-y+y[0]))
    assert loss32<1.e-7
    for j,u in enumerate(rows):
        assert int(u['s'])==s and int(u['n'])==8192
        e=abs(float(u['gain'])-y[j])
        assert e<1.e-11
        calc=np.mean((h['prediction'][:,j,:2].astype(float)-t)**2)
        assert abs(calc-float(u['mse']))<1.e-7
        assert float(u['export'])<1.e-5
        u.update(check=e,loss32=loss32)
    return rows
def report():
    rows=[];seeds=set()
    for m,r in CASES:
        for add in [0,1000,7000,10000,11000]:
            for l in range(32):
                s=seed(m,r)+add+l
                assert s not in seeds;seeds.add(s)
        rows.extend(audit(m,r))
    save('gainform_runs',rows)
    stats=[];pairs=[]
    for m in (1,2,3):
        v={}
        for key in dict.fromkeys(r['key']for r in rows):
            q=[u for u in rows if int(u['m'])==m and u['key']==key]
            assert [int(u['r'])for u in q]==list(range(R))
            view=lambda x:np.array([float(r[x])for r in q])
            mu={k:view(k).mean()for k in ['gain','mse','direction','acc','auc','brier','contrast','common']}
            est=view('gain');_,lo,hi=ci(est)
            v[key]=est
            stats.append(dict(m=m,key=key,**mu,lo=lo,hi=hi,numeric=view('numeric').max(),
                    log_numeric=view('log_numeric').max(),export=view('export').max()))
        for n in (2048,4096):
            for k in [h+str(n)for h in MODELS if h!='full']+['rb8192','hard8192','prior','medium','dense']:
                tag='full'+str(n)
                pairs.append(dict(m=m,n=n,first=tag,second=k,**contrast(v[tag]-v[k])))
    assert len(pairs)==66
    adjust(pairs)
    for q in pairs:q['both']=q['result']if q['result']==q['result_sign']else 0
    save('gainform_means',stats);save('gainform_comparison',pairs)
    print('max num.',max(u['numeric']for u in stats),'log',max(u['log_numeric']for u in stats))
    for k in dict.fromkeys(row['second']for row in pairs):
        z=[row for row in pairs if row['second']==k]
        print(k,[r['both']for r in z],*['%.3g'%(1000*u['delta'])for u in z])
if __name__=='__main__':report()
