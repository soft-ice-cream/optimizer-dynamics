"""Independent paired records and the frozen wide273 comparator (CPU only)."""
from pathlib import Path
from argparse import ArgumentParser
from simulate import draw, np
from predict import raw, limited

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
CONTROLS=ROOT/'controls'
SIZES={'dev':4800,'test':12000,'cal':65536}
SEED={'dev':205085,'test':205083,'cal':205081}
SPLITS=tuple(s+str(shift) for s in SIZES for shift in (0,1))
THRESHOLD=.60
GAMMA=.207

def save(path,**arrays):
    path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix('.building.npz')
    np.savez(tmp,**arrays)
    tmp.replace(path)

def generate(split):
    prefix=split[:-1]
    group=int(split[-1])
    size=SIZES[prefix]
    seed=SEED[prefix]+group
    if prefix=='cal':
        d={k:np.empty((size,)+shape,np.float64)
           for k,shape in [('a',(192,)),('pre',(96,)),('pos',()),('y',(96,))]}
        for j in range(32):
            sample,_=draw(np.random.SeedSequence([seed,j]),2048,bool(group))
            for k,x in sample.items():
                d[k][2048*j:2048*(j+1)]=x
    else:
        d,truth=draw(seed,size,bool(group))
        if prefix=='test':save(WORK/f'truth{group}.npz',**truth)
    assert all(len(x)==size and x.dtype==np.float64 and np.isfinite(x).all() for x in d.values())
    save(WORK/f'{split}.npz',**d)
    print('data',split,size,flush=True)

def frozen(a,pre,pos):
    b,x=raw(a,pre,pos,['wide273'])
    u=x[:,0]
    d=limited(b,np.where(np.maximum.accumulate(np.abs(u),axis=1)>THRESHOLD,u,0.))
    return b,d

def summarize(split):
    with np.load(WORK/f'{split}.npz') as f:
        a,pre,pos,y=[f[k] for k in ('a','pre','pos','y')]
    v=np.empty((len(pos),5),np.float64)
    for i in range(0,len(pos),128):
        k=slice(i,i+128)
        b,d=frozen(a[k],pre[k],pos[k])
        residual=y[k]-b
        power=np.mean(np.maximum(0.,d*(d+2*b)),1)
        assert np.max(power)<=.40+1e-10
        v[k]=np.column_stack([np.mean(d*d,1),np.mean(d*residual,1),
                               np.mean(residual**2,1),np.mean(d!=0.,1),pos[k]])
    assert np.isfinite(v).all() and np.max(v[:,0])<=.25+1e-10
    save(CONTROLS/f'{split}.npz',v=v)
    print('control',split,v.shape,flush=True)

def verify(splits):
    from hashlib import sha256
    hashes={'wide273.npz':'b1f0aab85be54ef6c1b7ca20dbc003013f82a06939ed2cdb6bd2dae0d19883bc',
            'history.npy':'b5f94cd637b42d62d0b5a1c2237a612a063512393f3a4224022eabca33853953'}
    for filename,digest in hashes.items():
        if sha256((ROOT/'weights'/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Frozen weight checksum failed for {filename}')
    with np.load(CONTROLS/'previous_examples.npz') as f:
        a,pre,pos,b,d=[f[k] for k in ('a','pre','pos','b','u')]
    for t in [1,8,23,50,90,96]:
        start,step=frozen(a[:,:96+t],pre,pos)
        np.testing.assert_allclose(start,b[:,:t],atol=1e-10,rtol=0.)
        np.testing.assert_allclose(step,d[:,:t],atol=3e-5,rtol=0.)
        np.testing.assert_allclose(start+GAMMA*step,b[:,:t]+GAMMA*d[:,:t],atol=1e-5,rtol=0.)
    print('PASS frozen model parameters, previous predictions and truncated prefixes')
    for split in splits:
        with np.load(CONTROLS/f'{split}.npz') as f:v=f['v']
        assert v.shape==(SIZES[split[:-1]],5) and v.dtype==np.float64 and np.isfinite(v).all()
        assert np.all((v[:,0]>=0.)&(v[:,0]<=.25+1e-10)) and np.all(v[:,2]>=0.)
        assert np.all((v[:,3]>=0.)&(v[:,3]<=1.)) and np.all((v[:,3]>0.)==(v[:,0]>0.))
        assert np.isin(v[:,4],[0.,.03,.1,.25,.5,1.]).all()
        assert np.all(v[:,1]**2<=v[:,0]*v[:,2]+1e-10)
    print('PASS structural checks for',len(splits),'paired splits')

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','data','control','verify'],default='all')
    parser.add_argument('--splits',choices=SPLITS,nargs='+',default=SPLITS)
    args=parser.parse_args()
    if args.stage in ('all','data'):
        for name in args.splits:generate(name)
    if args.stage in ('all','control'):
        for name in args.splits:summarize(name)
    if args.stage=='verify':verify(args.splits)
