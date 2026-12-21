"""Paired angular risks for the four simultaneous low-order references."""
from rotorx_multi_model import *
from rotorx_rate_report import *
from rotorx_rate_score import POOLED
from rotorx_multi_pre import PRIMARY_TAGS, SECONDARY_TAGS
def outpath(tag,m):return SAVE/f'multi_{tag}_{m}.npz'
def assemble(d,z,seconds):
    x=build(d,z,seconds)
    vectors=directions(z,seconds)
    p={k:z[k][None]for k in (*STATIC,'prior')}
    scalar={k:np.full_like(z['base'],np.nan+1j*np.nan)for k in vectors}
    gates={'gate_'+k:np.full((3,*z['base'].shape),np.nan+1j*np.nan)for k in CANDIDATES}
    ridge={k:np.full_like(z['base'],np.nan+1j*np.nan)for k in ('simple','brown')}
    seen=np.zeros(len(d['ids']),int)
    tr=read('multi_scalar_0_1')
    for fold,a,b,sel in fold_rows(d):
        if not np.any(sel):continue
        q={row['name']:float(row['q'])for row in tr if int(row['fold'])==fold}
        for k,w in vectors.items():
            scalar[k][sel]=bound(z['base'][sel]+q[k]*w[sel])
        small=subset(x,sel)
        for k in CANDIDATES:
            for j,seed in enumerate(seeds(fold)):
                model=load(network(k,fold,seed))
                assert int(model['fold'])==fold and int(model['seed'])==seed
                gates['gate_'+k][j,sel]=deploy(small,model)
        for k in ridge:
            arr=small['pred']
            if k=='brown':arr=np.concatenate([arr,small[k]],axis=-1)
            ridge[k][sel]=stack_predict(arr,load(network('ridge_'+k,fold,0))['ridge'])
        seen[sel]+=1
    assert np.all(seen==1)
    p.update(**{k:v[None]for k,v in scalar.items()},**gates,
                  **{'ridge_'+k:v[None]for k,v in ridge.items()})
    for k,v in p.items():
        if not np.isfinite(v).all()or abs(v).max()>1.00001:raise ArithmeticError(k)
    return p
def evaluate_case(tag,m):
    d,z=retrieve(tag,m)
    step=DURATION.get(tag,.2)
    all_predictions=assemble(d,z,step)
    y=records(tag,m,True)['target']
    j=np.argsort(d['note'])
    out=dict(ids=d['ids'][j],records=d['note'][j],frequency=d['frequency'][j],
             condition=d['condition'][j],grid=GRIDS[tag],order=m)
    for k,v in all_predictions.items():
        out['risk_'+k]=(abs(v[:,j]-y[j])**2).mean(2)
    for k,g in directions(z,step).items():
        out['moment_'+k]=((y-z['base'])*g.conj()).real.mean(1)[j]
        out['square_'+k]=(abs(g)**2).mean(1)[j]
    single=load(SAVE/f'path_{tag}_{m}.npz')
    for k in ('records','ids','order','grid','frequency','condition'):
        assert np.array_equal(out[k],single[k])
    for key in ('brown','base','local_half','source_half','white'):
        out['risk_single_'+key]=single['risk_'+key]
    archive(outpath(tag,m),out,True)
def average(tag,m):
    group=[load(outpath(t,m))for t in POOLED[tag]]
    out={}
    for k,value in group[0].items():
        if k.startswith(('risk_','moment_','square_')):
            out[k]=np.mean([v[k]for v in group],axis=0,dtype=float)
        else:
            assert all(np.array_equal(v[k],value)for v in group)
            out[k]=value
    archive(outpath(tag,m),out,True)
CONTROL=('base','weak','half','strong','matrix','prior','brown_sensor','brown_band','brown_reverse',
    'jitter','last','integrated','average','brown_const','temperature','scale','confidence','naive_joint','naive_mean',
    'naive_poly1','naive_power1','ridge_simple','ridge_brown','gate_brown','gate_pool','gate_direct',
    'single_brown','single_base','single_local_half')
NEURAL=('gate_simple','gate_pool','gate_brown_sensor','gate_jitter','gate_direct',
        'ridge_simple','ridge_brown','brown','base')
def gates(tag):
    rows=[]
    for m in (2,3,4):
        z=load(outpath(tag,m));ids=z['ids']
        groups,u=unit_means(ids,z['risk_gate_brown'])
        a=u.mean((0,2))
        for k in NEURAL:
            b=unit_means(ids,z['risk_'+k])[1].mean((0,2))
            delta=b-a
            lo,hi=confidence(delta)
            rows.append(dict(m=m,key='gate_brown',other=k,mean=a.mean(),alt=b.mean(),
                delta=delta.mean(),percent=100.*delta.mean()/b.mean(),
                low=lo,high=hi,wins=(delta>0.).sum(),groups=len(groups),p=exact(delta),holm='',**boot(groups,delta)))
    holm(rows)
    write(f'multi_{tag}_neural',rows)
def run(tags):
    for tag in tags:
        for m in (2,3,4):evaluate_case(tag,m)
    labels=[k for k,z in POOLED.items()if set(z)<=set(tags)]
    for key in labels:
        for m in (2,3,4):average(key,m)
    for tag in (*labels,*tags):
        rate_reports(tag,'multi','brown',CONTROL)
        gates(tag)
if __name__=='__main__':
    if sys.argv[1:]==['pooled']:
        for tag in POOLED:
            for m in (2,3,4):average(tag,m)
            rate_reports(tag,'multi','brown',CONTROL)
            gates(tag)
    else:run(sys.argv[1:]or SCHEDULE)
