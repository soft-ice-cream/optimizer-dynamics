"""Post hoc accounting of why the fixed-grid and scheduled tests disagree.
No new fits. All terms share a denominator of 1024 predictions per model.
"""
from knots_report import *

def summarize():
    u=load_b_models()
    rows=[];sw=[];test=[]
    for k in B_KEYS:
        for r in range(20):
            a=load(B_file(k,r));m=a['err'];v=a['ref'];i=np.arange(BATCH)[:,None];j=np.arange(2)[None,:]
            costs={name:[] for name in ('uniform','risk','hybrid','kernel')}
            for init in range(5):
                s=np.column_stack([b_sched(a['X'][:,p],a['C'][:,p],'field',u,init)for p in (0,1)])
                e={name:m[i,j,OPTIONS.index(name),s]for name in costs if name!='hybrid'}
                e['hybrid']=np.where(s==0,e['risk'],e['uniform'])
                for n,z in enumerate(LEVELS):
                    use=s==n
                    rows.append(dict(group=k,r=r,init=init,points=z,count=use.sum(),
                                     **{name:abs(b[use]).sum()/s.size for name,b in e.items()}))
                for name in costs:
                    d=row_metrics(np.stack([v,v+e[name]]),a['position'])
                    costs[name].append([d[key][1].mean()for key in ('density','posterior','truth','accuracy')])
            for name,values in costs.items():
                q=np.mean(values,axis=0)
                sw.append(dict(group=k,r=r,name=name,density=q[0],posterior=q[1],truth=q[2],accuracy=q[3]))
    base={(v['group'],int(v['r']),v['name']):v for v in table('knots_runs')}
    for a in sw:
        if a['name']=='hybrid':continue
        d=base[a['group'],a['r'],'field_'+a['name']]
        assert max(abs(float(d[key])-a[key]) for key in ('density','posterior','truth','accuracy'))<1.e-10
    save('knots_terms',rows);save('knots_swap',sw)
    stats=[]
    y={(u['group'],u['r'],u['name']):u for u in sw}
    for g,ks in [('main',B_KEYS[:4])]+[(k,[k])for k in B_KEYS]:
        for n in LEVELS:
            vals=[v for v in rows if v['group']in ks and v['points']==n]
            q={h:np.mean([u[h] for u in vals])for h in ('count','uniform','risk','kernel','hybrid')}
            stats.append(dict(group=g,n=n,delta=q['risk']-q['uniform'],**q))
        for m in ('density','posterior','truth','accuracy'):
            f=lambda a:np.mean([[y[k,r,a][m]for r in range(20)]for k in ks],0)
            for b in ('uniform','kernel','risk'):
                v=f(b);z=f('hybrid')
                test.append(dict(group=g,first='hybrid',second=b,metric=m,mean1=z.mean(),mean2=v.mean(),
                                 **contrast((v-z)*(1 if m in ('density','posterior')else -1))))
    prob(test);save('knots_swap_tests',test);save('knots_term_summary',stats)
    for row in stats:
        if row['group'] in ('main','B5'):
            print(row['group'],row['n'],*[round(float(row[k]),9)for k in ('count','uniform','risk','delta')])
    for row in test:
        if row['group'] in ('main','B5')and row['second']=='uniform':
            print(row['group'],row['metric'],row['both'],row['wins'],row['mean1'],row['mean2'])
if __name__=='__main__':summarize()
