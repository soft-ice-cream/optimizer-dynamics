"""Overlap-aware falsification checks on repeated records, without target labels."""
from rotorx_pair import spatial_fields
from rotorx_multi_pre import records
from rotorx_report import *
CHECKS=((1,2),(1,4),(2,4),(3,4),(1,8))
LEVELS=(1,3,5,7,9)
def restrictions(x):
    n,h,p=x.shape
    if h!=12 or p!=4 or n!=50:raise ValueError('expected record set')
    i,j=np.triu_indices(n,1)
    e=np.sum(abs(x)**2,axis=2).mean(1)
    denom=(e.sum()-e[i]-e[j])/(n-2)
    if np.min(denom)<=0.:raise ValueError('empty history')
    # Compute the sphere average once per record, then all pair contractions.
    L={};B={};C={}
    for k in range(h):
        a=x[:,k:];b=x[:,:h-k]
        m=a.transpose(0,2,1)@b.conj()/(h-k)
        tr=np.trace(m,axis1=1,axis2=2)
        dot=np.sum(m[i]*m[j].conj(),axis=(1,2))
        B[k]=.5*(dot+tr[i]*tr[j].conj()).real
        L[k]=np.sum(a*b.conj(),axis=2)
    for a,l in sorted(set(CHECKS)|{(0,L0)for L0 in (*LEVELS,2,4,8)}):
        r=h-a-l
        q=.5*np.mean((L[a][:,:r]*L[a][:,l:l+r].conj()+L[l][:,:r]*L[l][:,a:a+r].conj()).real,axis=1)
        C[a,l]=(B[a]+B[l]-.5*(q[i]+q[j]))/denom**2
    # Independent direct implementation on a deterministic subset.
    sub=np.arange(7,len(i),31)
    y=np.stack([x[i[sub]],x[j[sub]]],1)/np.sqrt(denom[sub,None,None,None])
    c0=spatial_fields(y,tuple(C))[1]
    error=max(abs(C[k][sub]-v).max()for k,v in c0.items())
    if error>1.e-10:raise ArithmeticError(error)
    values={'null_'+str(a)+'_'+str(l):C[a,l]-C[0,l]for a,l in CHECKS}
    for L0 in LEVELS:
        values['power_'+str(L0)]=C[0,L0]
        if L0+2 in LEVELS:values['drop_'+str(L0)]=C[0,L0]-C[0,L0+2]
    adjacent=(i%2==0)&(j==i+1)
    assert adjacent.sum()==25
    return {k:(v.mean(),v[adjacent].mean())for k,v in values.items()},error
def measure(tag):
    rows=[];means=[];tests=[];error=0.
    for m in range(1,5):
        d=records(tag,max(m,2))
        z=d['hist'][:,:,:,int(m>1)].transpose(0,2,1)
        box={}
        for g in np.unique(d['ids']):
            loc=np.nonzero(d['ids']==g)[0]
            code=np.array([int(s.split('_')[-1])for s in d['note'][loc]])
            assert np.array_equal(np.sort(code),np.arange(1,51))
            key=loc[np.argsort(code)]
            values,err=restrictions(z[key])
            error=max(error,err)
            for k,(a,b)in values.items():
                rows.append(dict(m=m,key=k,group=g,mean=a,adjacent=b,check=err))
                box.setdefault(k,[]).append((a,b))
        for k,values in box.items():
            x,y=np.array(values).T
            assert len(x)==24
            lo,hi=confidence(x)
            r=dict(m=m,key=k,groups=len(x),mean=x.mean(),low=lo,high=hi,adjacent=y.mean(),
                   wins=np.count_nonzero(x>0.),median=np.median(x))
            means.append(r)
            if k.startswith('null_'):tests.append(dict(**r,p=exact(x),holm=''))
    holm(tests)
    write('pair_real_'+tag+'_groups',rows)
    write('pair_real_'+tag+'_means',means)
    write('pair_real_'+tag+'_tests',tests)
    print(tag,len(tests),'hits',sum(v['holm']<.05 for v in tests),'min',
           min(v['holm']for v in tests),'error',error,flush=True)
if __name__=='__main__':
    for tag in ('rotor','d10','d30'):measure(tag)
