"""Audit reported statistics, archived sample predictions, masks and calibration."""
import os,sys
if '--torch' in sys.argv:os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from model import *
from metrics import cvar99
def compare(x,y,tol=1e-9):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=True)
def sample():
    # Sample indices are fixed without looking at either the inputs or the outcomes.
    parts=[]
    for i in (0,1,2):
        ix=np.arange(32)
        with np.load(WORK/f'test{i}.npz') as d:
            part={k:d[k][ix] for k in ('a','pre','pos','w','dup','y')}
        parts.append(dict(**part,idx=ix,domain=np.full(32,i)))
    np.savez_compressed(OUT/'sample.npz',**{k:np.concatenate([p[k] for p in parts]) for k in parts[0]})
def table(key,rows):
    with (OUT/(key+'.csv')).open(encoding='utf8') as f:data=list(csv.DictReader(f))
    assert len(data)==len(rows)
    for r,q in zip(rows,data):
        for k,v in r.items():
            if isinstance(v,(str,bool)):assert q[k]==str(v)
            elif not np.isclose(v,float(q[k]),rtol=1e-8,atol=1e-9,equal_nan=True):
                raise ValueError((key,k,v,q[k]))
def args(d,m,j=96):
    a=d['a'][:,:N+j]
    if m=='second273':a=np.column_stack([a[:,:N],d['w'][:,:j]])
    aux=None
    if m=='difference' or NETS.get(m)=='two':aux=d['w'][:,:j]
    if NETS.get(m)=='repeat':aux=d['dup'][:,:j]
    return a,d['pre'],d['pos'],aux
def models(d):
    from train import Net,torch
    torch.set_num_threads(1)
    hi=0.
    with torch.no_grad():
        net=Net().eval()
        for m,mode in NETS.items():
            a,h,p,s=args(d,m)
            x,b=batch(d,slice(None),mode)
            compare(design(a,h,p,anchor(a,h,p),s),x)
            net.load_state_dict({k:torch.from_numpy(v) for k,v in weight(m).items()})
            y=net(torch.from_numpy(x)).numpy()
            hi=max(hi,np.max(np.abs(y-run_net(x,weight(m)))))
    assert hi<2.e-5
    print('PASS CPU Torch vs NumPy, ten exported GRUs',hi,flush=True)
def inference(d):
    n=len(d['pos'])
    idx=d['idx']
    refs=[dict(np.load(OUT/f'test{i}.npz')) for i in range(3)]
    worst=0.
    for m in settings():
        z=estimate(*args(d,m),method=m,details=True)
        x=((z['pred']-d['y'])**2-(z['base']-d['y'])**2).mean(1)
        v=z['direction']
        assert np.all(v[np.arange(96)<z['start'][:,None]]==0) if scales()[m] else True
        assert np.all((v*v).mean(1)<=.25+1e-9)
        assert np.all(np.maximum(0,v*(v+2*z['base'])).mean(1)<=.40+1e-9)
        for i,ref in enumerate(refs):
            k=d['domain']==i
            a,r,t,_,_=ref[m][idx[k]].T
            g=scales()[m]
            compare(z['start'][k],np.where(g>0,t,96))
            compare(x[k],g*(g*a-2*r),1.e-5)
            compare((v[k]*v[k]).mean(1),a,1.e-5)
            compare((v[k]*(d['y'][k]-z['base'][k])).mean(1),r,1.e-5)
        for j in (range(1,96) if m==PRIMARY else [1,4,13,24,59,95]):
            zz=estimate(*args(d,m,j),method=m,details=True)
            gap=np.max(abs(zz['pred']-z['pred'][:,:j]))
            worst=max(worst,gap)
            compare(zz['start'],np.where(z['start']<j,z['start'],H))
    assert worst<1.e-5
    print('PASS',len(settings()),'methods, archived samples and prefix error',worst,flush=True)
def audit():
    from evaluate import calibrate,lock,check_scales
    from score import run
    lock();check_scales()
    s,rows=calibrate()
    assert s==scales()
    table('steps',rows)
    print('PASS',len(rows),'calibration steps',flush=True)
    results=run(False)
    for k,v in results.items():table(k,v)
    for i in range(3):
        p=dict(np.load(OUT/f'test{i}.npz'))
        for m in settings():
            a,b,t,c,pts=p[m].T
            assert np.isfinite(p[m]).all() and np.all((a>=0)&(a<=.25+1e-9))
            assert np.all((a>0)==(pts>0)) and np.all(pts<=H-t)
            base=p['legacy_base' if m=='legacy' else 'base']
            assert (b*b<=base*a+1e-10).all()
            g=s[m]
            x=g*(g*a-2*b)
            use=(a>0)&(g>0)
            if use.any():
                q=np.quantile(x[use],.99,method='inverted_cdf')
                compare(cvar99(x[use]),q+100*np.maximum(x[use]-q,0).mean())
    print('PASS paired tests, bootstrap, coverage, exact tail mass, positions and regimes')
if __name__=='__main__':
    if '--make' in sys.argv:sample()
    with np.load(OUT/'sample.npz') as f:ds=dict(f)
    if '--torch' in sys.argv:models(ds)
    else:inference(ds);audit()
