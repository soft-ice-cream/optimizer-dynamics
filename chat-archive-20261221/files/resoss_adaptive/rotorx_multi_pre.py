"""Single-episode four-transducer features and inference-time competitors."""
from rotorx_multi import *
from rotorx_pre import old_features
from rotorx_rate_pre import sample,GRIDS,DURATION
PRIMARY_TAGS=('d10','d30')
SECONDARY_TAGS=('d05','d15','d25')
EXTRA=('rotor','d20','tail')
SCHEDULE=(*PRIMARY_TAGS,*SECONDARY_TAGS,*EXTRA)
REG=(.01,.1,1.)
def records(tag,m,truth=False):
    d=sample(tag,m,truth)
    assert np.all(d['sensor'].reshape(-1,4)==np.arange(4))
    n=len(d['ids'])//4
    u={}
    for key in ('ids','note','source','condition','frequency'):
        arr=d[key].reshape(n,4)
        assert np.all(arr==arr[:,[0]])
        u[key]=arr[:,0]
    assert len(np.unique(u['note']))==len(np.unique(u['source']))==n
    k=len(GRIDS[tag])
    u.update(hist=d['hist'].reshape(n,4,H,2),ref=d['ref'].reshape(n,4,-1)[:,:,:k])
    if truth:u['target']=d['target'].reshape(n,4,k)
    u.update(m=m,n=n)
    return u
def regress(x,y,m):
    # x includes the current reference. Polynomial kernels are homogeneous
    # with the requested order and transform covariantly under common rotation.
    a=unit(x).transpose(0,2,1)
    y=unit(y).transpose(0,2,1)
    terms={}
    for label,G in [('poly',(a@a.transpose(0,2,1).conj()/4.)**m),
                    ('power',(a**m)@(a.transpose(0,2,1).conj()**m)/4.)]:
        A=G[:,:-1,:-1]
        r=G[:,[-1],:-1]
        for j,lam in enumerate(REG):
            fitted=r@np.linalg.solve(A+lam*np.eye(H),y)
            terms[label+str(j)]=bound(fitted[:,0])
    return terms
def alternatives(history,ref,m,h):
    x,y=check_inputs(history,ref,m,h)
    xx=unit(x)
    a=unit(y[:,:,:H])
    shift=xx[:,:,[-1]]*xx[:,:,:H].conj()
    # Equivariant estimate from an arbitrary reference transducer.
    bridged=(a@(shift**m).transpose(0,2,1))/H
    own=np.diagonal(bridged,axis1=1,axis2=2)
    other=(bridged.sum(2)-own)/3.
    # Principal right singular vector of the normalized first-order record.
    _,_,right=np.linalg.svd(x,full_matrices=False)
    common=unit(right[:,0,:])
    U=(common[:,[-1]]*common[:,:-1].conj())**m
    V=unit(shift.mean(1))**m
    # A drift estimate avoiding arbitrary query phases.
    w=np.angle(np.mean(xx[:,:,1:H]*xx[:,:,:H-1].conj(),axis=(1,2)))
    phase=char(w[:,None]*m*(H-1+h-np.arange(H)))
    def posterior(B):
        q=(y[:,:,:H]*B[:,None,:]).sum(2)
        return q*table(.08)(abs(q)**2)
    return dict(own=own,other=other,mean=bridged.mean(2),
                principal=np.mean(a*U[:,None,:],axis=2),joint=posterior(U),
                vote=posterior(V),velocity=posterior(phase),**regress(x,y[:,:,:H],m))
def neural_inputs(history,ref,m):
    n=len(history)
    h=history.reshape(n*4,H,2)
    r=ref.reshape(n*4,-1)
    x=unit(history[:,:,:,0])
    step=np.mean(x[:,:,1:]*x[:,:,:-1].conj(),axis=(1,2))
    speed=np.angle(step)
    v=np.repeat(speed,4)
    Q=np.zeros((n*4,4),complex)
    Q[:,:r.shape[1]]=r
    ctx,pred=old_features(h,Q,m,v)
    arr=ctx[:,:r.shape[1]].reshape(n,4,r.shape[1],-1)
    phases=unit(history[:,:,[-1],1])*char((speed*m)[:,None,None]*np.asarray(HORIZONS[:r.shape[1]]))
    return dict(local=arr,rawpred=pred[:,:r.shape[1]].reshape(n,4,r.shape[1],-1),anchor=phases)
def file(tag,m):return CACHE/f'multi_{tag}_{m}.npz'
def retrieve(tag,m):
    d=records(tag,m)
    z=load(file(tag,m))
    assert np.array_equal(z.pop('note'),d['note'])and np.array_equal(z.pop('ids'),d['ids'])
    assert np.array_equal(z.pop('grid'),GRIDS[tag])and int(z.pop('m'))==m
    return d,z
def compute(tag,m):
    out=file(tag,m)
    if out.exists():return
    d=records(tag,m)
    groups=np.unique(data('rotor2')['ids'])
    fold=np.searchsorted(groups,d['ids'])
    assert np.array_equal(groups[fold],d['ids'])
    result=neural_inputs(d['hist'],d['ref'],m)
    rows=[];pieces=[]
    for j,h in enumerate(GRIDS[tag]):
        start=time.perf_counter()
        a=d['hist'];x=d['ref'][:,:,j]
        z=reliable(a,x,m,h,(DURATION.get(tag,.2),fold))
        extra=alternatives(a,x,m,h)
        row=dict(tag=tag,m=m,h=h,n=len(a),seconds=time.perf_counter()-start,
           active=z['active'].mean(),omitted=z['missing'].max(),resolution=int(z['nodes'].max()),
           refine=np.sum(z['nodes']>4096),lowest=z['lowest'].min(),
           consistency=z['consistency'].max(),speed=abs(z['speed']).max())
        rows.append(row)
        print(tag,m,h,len(a),round(row['seconds'],2),row['refine'],round(row['active'],2),flush=True)
        item={k:v for k,v in z.items()if v.ndim==2}
        item.update({'naive_'+k:v for k,v in extra.items()})
        pieces.append(item)
    result.update({k:np.stack([v[k]for v in pieces],axis=2)for k in pieces[0]})
    assert all(np.isfinite(u).all()for u in result.values())
    result.update(note=d['note'],ids=d['ids'],grid=GRIDS[tag],m=m)
    write(f'multi_cost_{tag}_{m}',rows)
    archive(out,result)
def run(tags):
    if 'rotor'in tags:compute('rotor',2)
    for m in (2,3,4):
        for tag in tags:compute(tag,m)
if __name__=='__main__':run(sys.argv[1:]or SCHEDULE)
