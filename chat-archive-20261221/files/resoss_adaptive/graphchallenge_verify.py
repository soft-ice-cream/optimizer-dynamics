"""Check all paired archives and compare separate vs pooled Holm corrections."""
from common import *
from scipy.stats import ttest_1samp,binomtest
from paired_stats import adjust
SETTINGS={'':(5,45),'_response':(5,30),'_raw':(5,40),'_rawresponse':(5,30),
          '_averaging':(4,32),'_rawlearn':(4,20)}
def run():
    records=[];summary=[];fresh=[]
    for suffix,(n,count) in SETTINGS.items():
        tag='graphchallenge'+suffix
        folder=ROOT/(tag+'_locked')
        seedrows=table(tag+'_seeds')
        lookup={(int(v['i']),int(v['u']),v['key']):float(v['loss'])for v in seedrows}
        assert len(lookup)==len(seedrows)
        err=0.;total=0
        for i in range(n):
            for u in range(16):
                with np.load(folder/f'{u:02}_{i}.npz',allow_pickle=False) as d:
                    assert int(d['i'])==i and int(d['u'])==u
                    x=d['loss'];total+=len(x)
                    assert x.shape==(2048 if n==5 else 1024,len(d['keys']))
                    v=np.array([lookup[i,u,k]for k in d['keys']])
                    assert np.isfinite(x).all()
                    err=max(err,abs(v-x.mean(0)).max(),abs(v-d['matrix'][:,0]).max())
                    if n==4:
                        s=int(d['seed'])
                        if suffix=='_averaging':assert s==1890000000+400000*u+50000*i
                        else:assert s==1897000000+120000*u+25000*i
                        fresh.append((s,s+18000))
                    if suffix=='_rawresponse'and i==4:
                        with np.load(folder/f'{u:02}_1.npz') as z:
                            for field in ('gain','beta','info','C','H'):assert z[field]==d[field]
        assert err<1.e-11
        tests=[v for v in table(tag+'_tests')if v['metric']=='loss']
        assert len(tests)==count
        for row in tests:
            i=int(row['i'])
            x=np.array([lookup[i,u,row['ref']]-lookup[i,u,row['key']]for u in range(16)])
            p=ttest_1samp(x,0.).pvalue
            alt=binomtest(int(np.sum(x>0.)),int(np.sum(x!=0.))).pvalue
            assert np.max(abs(ci(x)-[float(row[k])for k in ('delta','lo','hi')]))<1.e-11
            assert abs(float(row['p'])-p)<1.e-10 and abs(float(row['sign'])-alt)<1.e-10
            records.append(dict(group=tag,i=i,key=row['key'],ref=row['ref'],delta=x.mean(),wins=int(np.sum(x>0.)),
                                p=p,sign=alt,within=float(row['holm']),within_sign=float(row['holm_sign']),
                                primary=1,holm='',holm_sign=''))
        summary.append(dict(group=tag,files=16*n,graphs=total,tests=count,error=err))
    fresh.sort()
    assert all(a[1]<b[0]for a,b in zip(fresh,fresh[1:]))
    assert adjust(records)==197
    sig=[dict(a,p=a['sign'])for a in records];assert adjust(sig)==197
    for x,y in zip(records,sig):x['holm_sign']=y['holm']
    save('graphchallenge_pooled',records);save('graphchallenge_verify',summary)
    print('archives',sum(r['files']for r in summary),'largest discrepancy',max(r['error']for r in summary))
    for r in summary:
        vals=[v for v in records if v['group']==r['group']]
        print(r['group'],len(vals),sum(v['holm']<.05 for v in vals),sum(v['holm_sign']<.05 for v in vals))
if __name__=='__main__':run()
