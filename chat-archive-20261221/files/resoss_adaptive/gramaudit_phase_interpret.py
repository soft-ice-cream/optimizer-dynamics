"""Independent recomputation of all phase tests and Fisher dispersions."""
from common import np,save,table,sys
from scipy.stats import ttest_1samp,binomtest
from gramaudit_phase_erm import layout,setup
import gramaudit_phase_trial as first
import gramaudit_phase_order_trial as second

def pvalues(v):
    if np.max(abs(v))==0.:return 1.,1.
    w=int(np.sum(v>0.))
    n=int(np.sum(v!=0.))
    return ttest_1samp(v,0.).pvalue,binomtest(w,n).pvalue

def adjust(p):
    values=np.array(p)
    return np.array([min(1.,max(a*np.sum(values>=a)for a in values if a<=v))for v in values])

def fisher(meta):
    b=meta['slope']
    p=meta['p']
    U=np.linalg.inv(np.eye(p)+np.outer(b,b))
    H=layout(p)[2]
    F=np.zeros((meta['dim'],meta['dim']))
    F[:p,:p]=U
    F[p:,p:]=.5*(U@H@U).reshape(len(H),-1)@H.reshape(len(H),-1).T
    return F

def dispersion(θ,F,n):
    m=len(θ)
    v=θ-θ.mean(0)
    a=np.einsum('na,ab,nb->n',v,F,v)
    total=n*a.sum()/(m-1.)
    leave=n*(a.sum()-m*a/(m-1.))/(m-2.)
    se=np.sqrt((m-1.)/m*np.square(leave-leave.mean()).sum())
    return total,se

def status(row,prefix):
    root,node=('p_',None)if not prefix else(prefix,prefix)
    t=float(row[root+'t_holm'])<.05
    s=float(row[root+'sign_holm'])<.05
    a=float(row['gain']if node is None else row[node[:-1]])
    w=int(row[prefix+'wins'])-int(row[prefix+'losses'])
    sign=lambda x:int(x>0.)-int(x<0.)
    both=sign(a)if t and s and sign(a)==sign(w)else 0
    return (sign(a)*t,sign(w)*s,both)

def run(order):
    job=second if order else first
    root='gramaudit_phase'+('_order'if order else '')
    data=job.load()
    tests=table(root+'_tests')
    means=table(root+'_means')
    R=job.REPS
    col=lambda i,n,name,k:np.array([float(data[i,n,name,j][k])for j in range(R)])
    records=[]
    checks=[]
    for i,(K,scenario)in enumerate(job.CASES):
        meta=setup(K,scenario)
        F=fisher(meta)
        for n in (job.SMALL,job.TRAIN):
            for name in job.METHODS:
                v=lambda k:col(i,n,name,k)
                θ=np.column_stack([v('theta'+str(j))for j in range(len(F))])
                value,se=dispersion(θ,F,n)
                row=dict(i=i,n=n,K=K,scenario=scenario,method=name,
                         dispersion=value,se=se,scaled=K*value,scaled2=K*K*value,
                         nloss=n*v('cv').mean(),direct=n*v('raw').mean(),
                         norm2=np.sum(np.square(θ.mean(0))),min_eig=v('min_eig').min(),
                         max_kkt=v('kkt').max(),edge=int(v('edge').sum()),
                         fallback=int(v('fallback').sum()))
                records.append(row)
                if name=='zero':continue
                for target in (('cv','slow')if order else ('cv',)):
                    err=v(target)-v('raw')
                    t,s=pvalues(err)
                    checks.append(dict(i=i,n=n,K=K,scenario=scenario,method=name,score=target,
                                       discrepancy=err.mean(),se=err.std(ddof=1)/np.sqrt(R),p_t=t))
    for u,v in zip(checks,adjust([q['p_t']for q in checks])):u['p_t_holm']=v
    nraw=len(records)
    assert nraw==len(means)
    save(root+'_dispersion',records)
    save(root+'_consistency',checks)
    print(root,'raw',nraw,'consistency',len(checks),'min Holm',min(x['p_t_holm']for x in checks))
    specs=[('cv','p_'),('raw','direct_')]
    if order:specs.append(('slow','slow_'))
    for family in sorted(set(r['family']for r in tests)):
        z=[r for r in tests if r['family']==family]
        for key,prefix in specs:
            pv=[]
            for r in z:
                i,n=int(r['i']),int(r['n'])
                val=col(i,n,r['baseline'],key)-col(i,n,r['method'],key)
                p=pvalues(val)
                assert abs(val.mean()-float(r['gain'if key=='cv'else prefix[:-1]]))<2.e-13
                assert abs(val.std(ddof=1)/np.sqrt(R)-float(r['se'if key=='cv'else prefix+'se']))<2.e-13
                assert int(np.sum(val>0.))==int(r['wins'if key=='cv'else prefix+'wins'])
                for idx,tag in enumerate(('t','sign')):
                    assert abs(p[idx]-float(r[prefix+tag]))<1.e-11
                pv.append(p)
            for j,tag in enumerate(('t','sign')):
                actual=adjust(np.array(pv)[:,j])
                given=[float(r[prefix+tag+'_holm'])for r in z]
                assert np.max(abs(actual-given))<1.e-10
    totals=[]
    for target in sorted(set(r['method']for r in tests)):
        x=[r for r in tests if r['method']==target]
        for by in (('family',),('baseline',),('baseline','n'),('baseline','scenario'),('baseline','n','scenario')):
            for group in sorted(set(tuple(r[k]for k in by)for r in x)):
                z=[r for r in x if tuple(r[k]for k in by)==group]
                row=dict(method=target,family='',baseline='',n='',scenario='',count=len(z))
                row.update(dict(zip(by,group)))
                for key,prefix in specs:
                    state=np.array([status(r,''if key=='cv'else prefix)for r in z])
                    for j,tag in enumerate(('t','sign','both')):
                        row[key+'_'+tag+'_pos']=int(np.sum(state[:,j]>0))
                        row[key+'_'+tag+'_neg']=int(np.sum(state[:,j]<0))
                    v=np.array([float(r['gain'if key=='cv'else prefix[:-1]])for r in z])
                    row[key+'_pos']=int(np.sum(v>0.))
                    for q,u in zip(('min','median','max'),np.quantile(v,[0.,.5,1.])):
                        row[key+'_'+q]=u
                totals.append(row)
                if len(by)==1:
                    print(target,group[0],len(z),row['cv_both_pos'],row['cv_both_neg'],
                          row['raw_both_pos'],row['raw_both_neg'],format(row['cv_median'],'.4g'))
    save(root+'_totals',totals)

if __name__=='__main__':run(sys.argv[1]=='second')
