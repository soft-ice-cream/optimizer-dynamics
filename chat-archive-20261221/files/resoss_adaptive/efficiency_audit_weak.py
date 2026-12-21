"""Post-hoc weak-label checks and output-gradient noise comparisons.

Every fit/teacher entry uses its own original 2,048 training records. A
distinct training run, not an individual record, is the unit for each t test.
"""
from common import ROOT,np,save,sys
from efficiency_audit_stats import holm
from scipy.special import roots_legendre,stdtr,stdtrit
from scipy.special import softmax
N=2048
LABELS=('hard','local','rb','pathOwn','heatOwn','prior','all','teacher')
FEATURES=('constant','analytic','clock','teacher_score','teacher_curv','energy','teacher1','teacher2')
def minibatch(m,u):
    path=ROOT/'efficiency_cache'/f'trial_{m}_{u}.npz'
    fields=('dh','dj','energy','y_odd','y_even')+tuple('label_'+k for k in LABELS)
    if path.exists() and '--regenerate' not in sys.argv:
        with np.load(path,allow_pickle=False) as p:
            return {k:p['train__'+k][:N] for k in fields}
    if '--regenerate' in sys.argv:
        from efficiency_data import train_set
        d=train_set(N,2*N,m,1770000000+2500000*m+70000*u)
        d.update(y_odd=d['y']['odd'],y_even=d['y']['even'])
        return {k:d[k][:N] for k in fields}
    raise FileNotFoundError('Training cache omitted. Use --regenerate.')

def gradients(d):
    # Predicted moment of the shared analytic base, before neural training.
    x,w=roots_legendre(48)
    theta=.8*x
    p=np.clip(d['y_even'][:,8],1.e-12,1.-1.e-12)
    l0=d['y_odd'][:,5,None]*theta-.5*theta**2*d['y_even'][:,5,None]+np.log1p(-p[:,None])
    l1=d['y_odd'][:,6,None]*theta-.5*theta**2*d['y_even'][:,6,None]+np.log(p[:,None])
    mass=softmax(np.logaddexp(l0,l1)+np.log(w),axis=1)
    init=mass@np.column_stack([x,1.5*x*x-.5])
    teacher=d['label_teacher'][:,:2]
    f=np.column_stack([np.ones(N),init[:,0],2.*p-1.,np.tanh(d['dh']/3.),
                      np.log1p(d['dj'])-2.,np.log1p(d['energy'])-2.,teacher])
    assert f.shape==(N,len(FEATURES))
    hard=d['label_hard'][:,:2]
    assert np.isfinite(f).all()
    return {k:(f.T@(d['label_'+k][:,:2]-hard)/N,
               np.mean(np.sum((init-d['label_'+k][:,:2])**2,axis=1)))for k in LABELS}

def stats(x):
    mean=x.mean()
    se=x.std(ddof=1)/np.sqrt(len(x))
    radius=stdtrit(len(x)-1,.975)*se
    return dict(mean=mean,lo=mean-radius,hi=mean+radius,p=2.*stdtr(len(x)-1,-abs(mean)/se))

def run():
    tests=[]
    gradient=[]
    for m in (1,2,3):
        allruns=[gradients(minibatch(m,u))for u in range(24)]
        base=np.array([r['hard'][1]for r in allruns])
        local=np.array([r['local'][1]for r in allruns])
        for k in LABELS:
            energy=np.array([r[k][1]for r in allruns])
            gradient.append(dict(m=m,key=k,energy=energy.mean(),relative_to_hard=energy.mean()/base.mean(),
                 excess_vs_local=np.mean(energy-local),lower_than_local=np.sum(energy<local),
                 biased=(k=='teacher')))
            if k=='hard':continue
            raw=np.array([r[k][0]for r in allruns])
            for j,name in enumerate(FEATURES):
                for i in range(2):
                    tests.append(dict(m=m,key=k,feature=name,moment=i+1,**stats(raw[:,j,i])))
    assert len(tests)==3*7*8*2
    adj=holm([row['p']for row in tests])
    for row,p in zip(tests,adj):row['holm']=p
    save('efficiency_audit_weak',tests)
    save('efficiency_audit_gradients',gradient)
    for k in LABELS:
        print(k,[round(r['relative_to_hard'],5)for r in gradient if r['key']==k],
              'weak rejections',sum(1 for r in tests if r['key']==k and r['holm']<.05),flush=True)

if __name__=='__main__':
    run()
