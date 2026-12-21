"""Independent replicate pairing, raw effect sizes and separate multiplicity control."""
from system6 import *
from scipy.stats import t,binomtest
from collections import Counter
def load_parts(name,m):
    return [row for w in range(m)for row in read(name+'_part'+str(w))]
def interval(x):
    y=np.asarray(x)
    a=y.mean()
    se=y.std(ddof=1)/np.sqrt(len(y))
    e=t.ppf(.975,len(y)-1)*se
    return a,a-e,a+e
def paired(x,y):
    d=np.array(y)-np.array(x)
    assert len(d)==R and np.isfinite(d).all()
    m,l,h=interval(d)
    w=(d>0).sum();lost=(d<0).sum()
    s=d.std(ddof=1)/np.sqrt(R)
    return dict(first=np.mean(x),other=np.mean(y),gain=m,low=l,high=h,
           wins=w,loss=lost,p=2*t.sf(abs(m)/s,R-1)if s else float(m==0),
           sign=binomtest(int(w),int(w+lost)).pvalue if w+lost else 1.)
def holm(rows):
    for field in ('p','sign'):
        h=0.
        for k,a in enumerate(sorted(rows,key=lambda q:q[field])):
            h=max(h,min(1.,(len(rows)-k)*a[field]))
            a['adj_'+field]=h
    for a in rows:
        sign=np.sign(a['gain'])
        a['pass_both']=int(sign)if a['adj_p']<.05 and a['adj_sign']<.05 and sign==np.sign(a['wins']-a['loss'])else 0
    return Counter(x['pass_both']for x in rows)
def scores(net=False):
    rows=load_parts('net',5)if net else load_parts('runs',4)
    label='net' if net else 'ridge'
    if net:print('MLP warnings',sum(int(k['warn'])for k in rows))
    D={(v['case'],int(v['n']),int(v['lag']),v['name'],int(v['r'])):v for v in rows}
    names=list(dict.fromkeys(a['name']for a in rows))
    assert len(D)==len(rows)==20*R*len(names)
    main=[];diag=[];means=[]
    for case in CASES:
        for n in (64,1024):
            for lag in (1,3):
                tag=dict(case=case,n=n,lag=lag)
                def vec(name,key):return np.array([float(D[case,n,lag,name,r][key])for r in range(R)])
                metrics=['mse','source']if net else ['mse','source','brier']
                for name in names:
                    means.append(dict(**tag,name=name,**{k:vec(name,k).mean()for k in metrics}))
                    for key in metrics:
                        if name=='flow':continue
                        row=dict(**tag,compare=name,metric=key,**paired(vec('flow',key),vec(name,key)))
                        if not net and case=='one'and name in ('actions','history','raw','generic','slow','pca','rrr','full') and key=='mse':main.append(row)
                        else:diag.append(row)
    if not net:
        assert len(main)==32;print('MAIN',holm(main));put('primary',main)
    print(label,'diagnostics',len(diag),holm(diag))
    put(label+'_means',means);put(label+'_diagnostic',diag)
    for a in main:print(a['n'],a['lag'],a['compare'],round((1-a['first']/a['other'])*100,3),a['wins'],a['pass_both'])
def selections():
    rows=load_parts('choices',4)
    assert len(rows)==400
    counts=[]
    for c in CASES:
        for n in (64,1024):
            for lag in (1,3):
                v=[a for a in rows if a['case']==c and int(a['n'])==n and int(a['lag'])==lag]
                assert len(set(a['r']for a in v))==20
                target={'0-1','0-5'}if c=='two'else {'0-1'}
                counts.append(dict(case=c,n=n,lag=lag,**{k:sum(a[k]in target for a in v)for k in ('flow','generic','slow')},
                   both=sum({a['flow'],a['second']}=={'0-1','0-5'} for a in v),
                   saturation=np.mean([float(a['sat'])for a in v]),peak=max(float(a['largest'])for a in v)))
    put('selection',counts)
def restarts(S):
    rows=load_parts('restart_'+str(S),4)
    d={(b['case'],int(b['lag']),b['keep'],int(b['r'])):b for b in rows}
    assert len(d)==len(rows)==800
    means=[];paired_rows=[]
    for c in CASES:
        for lag in (1,3):
            for k in ('I_mean','I_trig','I_rbf','Z_mean','Z_trig','Z_rbf'):
                def vals(n):return np.array([float(d[c,lag,n,r][k])for r in range(R)])
                for policy in ('actions','first','last','both'):
                    m,l,h=interval(vals(policy))
                    means.append(dict(case=c,lag=lag,metric=k,keep=policy,mean=m,low=l,high=h))
                if k.startswith('I'):
                    for a,b in [('first','actions'),('first','last'),('both','first')]:
                        paired_rows.append(dict(case=c,lag=lag,metric=k,keep=a,base=b,**paired(vals(a),vals(b))))
    print('restart',S,holm(paired_rows))
    put('restart_'+str(S)+'_means',means)
    put('restart_'+str(S)+'_paired',paired_rows)
if __name__=='__main__':
    if 'ridge'in sys.argv:scores();selections()
    if 'net'in sys.argv:scores(True)
    for s in [32,64]:
        if str(s)in sys.argv:restarts(s)
