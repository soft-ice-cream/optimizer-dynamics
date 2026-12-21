"""Pre-specified falsification tests. Historical frames only."""
from rotorx_multi_pre import records
from rotorx_report import *
import rotorx_resonant as shared
import rotorx_local as local
TAGS=('rotor','d10','d30')
def energy(x):return np.mean(abs(x)**2,axis=1)
def scales(X,ids):
    p=energy(X);out=np.zeros_like(p)
    for a in np.unique(ids):
        j=ids==a
        assert j.sum()==50
        out[j]=(p[j].sum(0)-p[j])/49.
    if np.min(out)<=0.:raise ArithmeticError('energy')
    return out
def get(tag,m):
    d=records(tag,max(2,m))
    return d['ids'],d['hist'].transpose(0,2,1,3)
def observed_shared(tag,m):
    ids,z=get(tag,m)
    X,Y=z[:,:,:,0],z[:,:,:,1]
    ex=scales(X,ids);ey=scales(Y,ids)
    w=ex.sum(1)*ey.sum(1)
    denom=np.column_stack([w,w-np.sum(ex*ey,axis=1)])
    a=shared.moments(X,Y,m,True)
    assert np.min(denom)>0.
    values={}
    for j,k in enumerate(('all','cross')):
        for label,v in a.items():
            val=v[:,j]/denom[:,j]
            values[label+'_'+k]=val.real
            values['imag_'+label+'_'+k]=val.imag
    return ids,values
def observed_local(tag,m):
    ids,z=get(tag,m)
    x=z[:,:,:,int(m>1)]
    scale=scales(x,ids).sum(1)
    D=local.products(x)/scale[:,None]**2
    return ids,local.summaries(D)
def run(name,orders,measure,main):
    means=[];groups=[];tests=[]
    for tag in TAGS:
        for m in orders:
            ids,values=measure(tag,m)
            units=np.unique(ids)
            if len(units)!=24:raise ValueError
            for k,y in values.items():
                v=np.array([np.mean(y[ids==g])for g in units])
                low,high=confidence(v)
                r=dict(tag=tag,m=m,key=k,groups=len(units),mean=v.mean(),median=np.median(v),
                     low=low,high=high,wins=np.sum(v>0),**boot(units,v))
                means.append(r)
                for g,x in zip(units,v):groups.append(dict(tag=tag,m=m,key=k,group=g,mean=x))
                if k in main:tests.append(dict(**r,p=exact(v),holm=''))
    holm(tests)
    assert len(tests)==len(TAGS)*len(orders)*len(main)
    write(name+'_means',means);write(name+'_groups',groups);write(name+'_tests',tests)
    print(name,len(tests),'hits',sum(r['holm']<.05 for r in tests),'smallest',min(r['holm']for r in tests),flush=True)
if __name__=='__main__':
    run('resonant_real',(2,3,4),observed_shared,('uniform_all','uniform_cross','physical_all','physical_cross'))
    run('local_real',(1,2,3,4),observed_local,('g1','g2','g3','g12','g23','g123'))
