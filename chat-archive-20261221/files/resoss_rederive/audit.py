"""Reconstruct the tables from stored per-start variances, fitted heads and a fresh replay of test samples."""
from confirm import *
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))
def verify():
    for record,src in [('fixed',ROOT),('reference',SOURCE)]:
        for k,v in json.loads((OUT/(record+'.json')).read_text()).items():
            assert hashlib.sha256((src/k).read_bytes()).hexdigest()==v, k
    tab=read('blocks')
    tests=[design(8192,s,bool(i),True) for i,s in enumerate(TESTS)]
    assert len(tab)==BLOCKS*3*11
    result=read('summary')
    assert len(result)==33
    seen=set()
    for line in tab:
        tr,te,i=[int(line[key]) for key in ('train','test','block')]
        m=line['method']
        assert (tr,te,i,m) not in seen
        seen.add((tr,te,i,m))
        with np.load(OUT/('block_%d_%02d.npz'%(tr,i))) as f:
            risk,var,base=score(f[m+'_w'],tests[te])
            np.testing.assert_allclose(risk,f[m+'_risk'+str(te)],atol=1.e-12,rtol=1.e-12)
            v=[risk.mean(),var,base,f[m+'_g'].mean(),f[m+'_m'].mean()]
            np.testing.assert_allclose(v,[float(line[k]) for k in ('risk','noise','base','grad','m')],atol=1.e-12,rtol=1.e-12)
            if m=='anti':
                mask=~f['nonlinear']
                np.testing.assert_allclose(f['anti_g'][mask],f['step_g'][mask],atol=1.e-12)
                for k in ['m','g']:
                    assert np.all(f['anti_'+k]+f['wrong_'+k]-2*f['step_'+k]>=-1.e-11)
    for row in result:
        def blockvec(method,metric):
            return np.array([float(d[metric]) for d in tab if d['method']==method and
                  (row['train'],row['test'])==(d['train'],d['test'])])
        for metric in ('m','grad','noise','risk'):
            v=blockvec(row['method'],metric);b=blockvec('step',metric)
            assert len(v)==len(b)==BLOCKS
            np.testing.assert_allclose([float(row[metric+k]) for k in ('','_gain','_drop','_lo','_hi','_wins')],
               [np.mean(v),1-np.mean(v)/np.mean(b),*ci(b-v),np.sum(b>v)],atol=1.e-12)
    return tab
def comparison():
    rows=[]
    for name,blocks,base,split in [('ablation',6,'step','stress'),('harmonic',8,'average','stress'),('blocks',12,'raw','train')]:
        source=read(name)
        for tr in ('0','1'):
            tab=[r for r in source if r[split]==tr and r.get('test',tr)==tr]
            def array(m,k):
                v=sorted((int(r['block']),float(r[k])) for r in tab if r['method']==m)
                assert [a for a,b in v]==list(range(blocks))
                return np.array([b for a,b in v])
            for m in sorted(set(r['method'] for r in tab)):
                for k in ('grad','noise','risk','shared','separate','active','seconds','forward'):
                    if k not in tab[0]:continue
                    v=array(m,k);b=array(base,k)
                    a,l,h=ci(b-v)
                    rows.append(dict(file=name,stress=tr,baseline=base,method=m,metric=k,
                         mean=v.mean(),gain=1-v.mean()/b.mean(),drop=a,lo=l,hi=h,wins=(b>v).sum()))
    save('comparisons',rows)
if __name__=='__main__':
    print('Verified rows',len(verify()))
    comparison()
