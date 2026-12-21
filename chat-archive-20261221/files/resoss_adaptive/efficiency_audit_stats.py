"""Standalone recheck from summaries, with sign-randomization and timer audits."""
from common import np,save,table
from scipy.special import stdtr,stdtrit
from math import comb

MAIN=('hard','hard4','hard8','rb4','pathOwn','heatOwn','prior','teacher','all1','all','fm8','fcflow','analytic')

def holm(x):
    i=np.argsort(x)
    adjusted=np.maximum.accumulate(np.asarray(x)[i]*np.arange(len(x),0,-1))
    return np.minimum(1.,adjusted[np.argsort(i)])

def signflip(v):
    # Exact two-sided test using a meet-in-the-middle sum over all 2^24 signs.
    # Null: independent symmetry about zero, not just a zero population mean.
    def sums(a):
        s=np.array([0.])
        for z in a:
            s=np.concatenate((s-z,s+z))
        return np.sort(s)
    lo,hi=np.array_split(v,2)
    a,b=sums(lo),sums(hi)
    tol=1.e-12*sum(abs(v))
    threshold=abs(v.sum())-tol
    if threshold<=0.:return 1.
    above=np.searchsorted(b,threshold-a,side='left')
    return min(1.,2.*int(np.sum(len(b)-above))/(len(a)*len(b)))

def pairs():
    allrows=table('efficiency_runs')
    assert len(allrows)==72*32
    r={(int(row['m']),int(row['u']),row['key']):float(row['gain']) for row in allrows}
    assert len(r)==72*32
    primary={(int(row['m']),row['other']):row for row in table('efficiency_comparison') if row['primary']=='1'}
    assert len(primary)==39 and set(primary)=={(m,k)for m in (1,2,3)for k in MAIN}
    rows=[]
    for m in (1,2,3):
        for k in MAIN:
            v=np.array([r[m,u,'local']-r[m,u,k] for u in range(24)])
            m0=v.mean()
            se=v.std(ddof=1)/np.sqrt(len(v))
            t=abs(m0)/se
            p=2.*stdtr(23,-t)
            wins=(v>0.).sum()
            n=(v!=0.).sum()
            b=min(n-wins,wins)
            sign=min(1.,2.*sum(comb(n,i)for i in range(b+1))/2**n)
            flip=signflip(v)
            delta=stdtrit(23,.975)*se
            rows.append(dict(m=m,other=k,delta=m0,lo=m0-delta,hi=m0+delta,plus=wins,p=p,sign=sign,flip=flip,
                             min_drop_one=(v.sum()-v.max())/23,max_drop_one=(v.sum()-v.min())/23))
    for key,name in [('p','holm'),('sign','holm_sign'),('flip','holm_flip')]:
        adjusted=holm([row[key]for row in rows])
        for i,row in enumerate(rows):
            row[name]=adjusted[i]
        print(key,len(rows),int((adjusted<.05).sum()),flush=True)
    for row in rows:
        ref=primary[row['m'],row['other']]
        row['error']=max(abs(float(ref[k])-row[k])for k in ('delta','lo','hi','plus','p','sign','holm','holm_sign'))
        assert row['error']<1.e-10
    save('efficiency_audit_stats',rows)

def timing():
    def read_stage(phase):
        raw=table('efficiency_time_'+phase)
        assert len(raw)==588
        out={(int(r['m']),int(r['u']),r['key']):r for r in raw}
        assert len(out)==588
        return out
    a=read_stage('prepare')
    b=read_stage('fit')
    assert set(a)==set(b)
    summary={(int(r['m']),r['key']):r for r in table('efficiency_time_summary')}
    assert len(summary)==42
    allkeys=sorted(set(key for m,u,key in a))
    assert len(allkeys)==14
    rows=[]
    for m in (1,2,3):
        for phase in (a,b):
            for u in range(14):
                assert sorted(int(phase[m,u,k]['position'])for k in allkeys)==list(range(14))
            for k in allkeys:
                assert sorted(int(phase[m,u,k]['position'])for u in range(14))==list(range(14))
        for key in allkeys:
            elapsed={}
            for k in ('local',key):
                left=[a[m,u,k]for u in range(14)]
                right=[b[m,u,k]for u in range(14)]
                assert all(t[j]==s[j] for t,s in zip(left,right)for j in ('n','seed','position','mode'))
                assert all(int(t['seed'])==1770000000+m*2500000+u*70000 for u,t in enumerate(left))
                assert max(float(t['error'])for t in left+right)<1.e-7
                elapsed[k]={}
                for metric in ('wall','cpu'):
                    prep=np.array([float(t[metric])for t in left])
                    fit=np.array([float(t[metric])for t in right])
                    elapsed[k][metric]=prep+fit
                    if metric=='wall':elapsed[k].update(prepare=prep,fit=fit)
            e=elapsed[key]
            e.update(relative=e['wall']/elapsed['local']['wall'],cpu_relative=e['cpu']/elapsed['local']['cpu'])
            line={'m':m,'key':key,'n':int(summary[m,key]['n']),'paired_slower':np.sum(e['relative']>1.)}
            for metric,v in e.items():
                for suffix,p in zip(('_q1','','_q3'),(25,50,75)):
                    line[metric+suffix]=np.percentile(v,p)
            line['error']=max(abs(float(summary[m,key][k])-line[k])for k in line if k not in ('m','key','paired_slower'))
            assert line['error']<1.e-12
            rows.append(line)
    save('efficiency_audit_time',rows)

if __name__=='__main__':
    pairs()
    timing()
