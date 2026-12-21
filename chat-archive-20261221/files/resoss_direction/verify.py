"""Check the release without regenerated simulations. --make writes a small fixture."""
import sys
if '--torch' in sys.argv:
    # Prevent duplicate OpenMP runtimes when comparing CPU Torch and MKL on Windows.
    import os
    os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
    from data import np
    import torch
from starts import *
from freeze import check,METHODS
def make():
    rows=[]
    for i in (0,1,2):
        f=read('test'+str(i))
        with np.load(OUT/f'test{i}.npz') as v:
            t=v['main']
            ix=np.r_[np.flatnonzero(t==H)[:8],np.flatnonzero(t<H)[:24]]
        rows.append(dict(a=f['a'][ix],h=f['pre'][ix],p=f['pos'][ix],y=f['y'][ix],idx=ix,group=np.full(len(ix),i)))
    np.savez_compressed(OUT/'samples.npz',**{k:np.concatenate([d[k] for d in rows]) for k in rows[0]})
def check_table(key,rows):
    with (OUT/(key+'.csv')).open(encoding='utf8') as f: data=list(csv.DictReader(f))
    assert len(data)==len(rows)
    for row,ref in zip(rows,data):
        for k,x in row.items():
            if isinstance(x,(str,bool)):assert str(x)==ref[k]
            else:
                if not np.isclose(x,float(ref[k]),rtol=1e-7,atol=1e-9,equal_nan=True):
                    raise ValueError((key,k,ref[k],x))
def test_torch(a,h,p):
    from train_direction import Net,limit,torch
    b,u=propose(a,h,p)
    x=features(a,h,p,b)
    net=Net().eval()
    errors=[]
    with torch.no_grad():
        for m in METHODS:
            w=weight(m if m!='old' else 'wide273')
            net.load_state_dict({k:torch.from_numpy(v) for k,v in w.items()})
            y=net(torch.from_numpy(x)).numpy()
            q=raw(a,h,p,[m if m!='old' else 'wide273'])[1][:,0]
            errors.append(np.max(abs(y-q)))
            np.testing.assert_allclose(q,y,atol=2e-5,rtol=0.)
    print('Torch vs numpy max absolute GRU gap',max(errors))
    rng=np.random.default_rng(207111)
    errors=[]
    for c in (.05,.5,1.,3.):
        bb=rng.normal(size=(2000,96))
        xx=rng.normal(size=bb.shape)*c
        y=limit(torch.from_numpy(bb),torch.from_numpy(xx)).numpy()
        err=np.max(np.abs(y-limited(bb,xx)))
        errors.append(err)
        assert err<1.e-5
    print('vectorized/sequential max abs difference',max(errors))
def test_inference(a,h,p,y,idx,group):
    d=reconstruct(a,h,p,calibrated=True,details=True)
    g=json.loads((OUT/'scales.json').read_text())['both273']
    np.testing.assert_allclose(d['pred'],d['base']+g*d['direction'])
    max_err=0.
    for j in range(1,H):
        q=reconstruct(a[:,:N+j],h,p,calibrated=True,details=True)
        err=np.max(abs(q['pred']-d['pred'][:,:j]))
        max_err=max(max_err,err)
        np.testing.assert_array_equal(q['start'],np.where(d['start']<j,d['start'],H))
    assert max_err<1.e-5
    print('prefix tests 1..95, max drift',max_err,flush=True)
    for i in (0,1,2):
        r=group==i
        with np.load(OUT/f'test{i}.npz') as f:
            for m in METHODS:
                out=reconstruct(a[r],h[r],p[r],m,details=True)
                t=out['start'];b=out['base'];v=out['direction']
                np.testing.assert_array_equal(t,f['main'][idx[r]])
                assert (v[np.arange(H)<t[:,None]]==0).all()
                assert np.max(np.mean(np.maximum(0.,v*(2*b+v)),1))<=.4+1e-9
                assert np.max(np.mean(v*v,1))<=.25+1e-9
                q=f['main__'+m][idx[r],:2]
                np.testing.assert_allclose(q,np.column_stack(stats(v,y[r]-b)),atol=3e-6,rtol=0.)
                dl=np.mean((out['pred']-y[r])**2-(b-y[r])**2,1)
                np.testing.assert_allclose(dl,.254*(.254*q[:,0]-2*q[:,1]),atol=3e-6,rtol=0.)
    print('inference/energies/archived predictions passed',flush=True)
if __name__=='__main__':
    check()
    if '--make' in sys.argv:make()
    with np.load(OUT/'samples.npz') as f:sample=dict(f)
    if '--torch' in sys.argv:
        test_torch(sample['a'],sample['h'],sample['p'])
        sys.exit(0)
    from evaluate import calibrate
    from report import run
    from pair_bound import run as pair
    test_inference(**sample)
    s,steps=calibrate()
    assert s==json.loads((OUT/'scales.json').read_text())
    check_table('steps',steps)
    print('calibration steps',len(steps),flush=True)
    tables=run(False)
    for k,v in tables.items():check_table(k,v)
    for r in tables['summary']:
        if r['rule']!='main' or r['stage']!='fixed':continue
        i=r['domain']
        with np.load(OUT/f'test{i}.npz') as f:
            a,b=f['main__'+r['method']][:,:2].T
            assert np.all((a>0)==(f['main']<H))
            active=a>0
            x=.254*(.254*a[active]-2*b[active])
            q=np.quantile(x,.99,method='inverted_cdf')
            np.testing.assert_allclose(q+100*np.maximum(0.,x-q).mean(),r['cvar'],atol=1.e-11)
    audit,curves=pair(False)
    check_table('pair_check',audit);check_table('pair_overlap',curves)
    print('PASS tables, tail mass, matched comparisons, paired paths, Gaussian innovation covariance')
