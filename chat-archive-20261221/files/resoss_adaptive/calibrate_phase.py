"""Estimate a shared angular offset from independent observations only, validate on untouched query blocks."""
from orientation import *
from harmonic_net import handcrafted
from scipy.special import i0e,i1e
from readout_test import gain
SIZES=(16,64,256,1024,4096)
REPS=24
def detectors():
    # Exactly regenerate two frozen training rules because only seed zero was saved as raw weights.
    heads=[]
    for j in range(REPS):
        s=111000000+30000*j
        norm=normalizer(s+50,.06,'slim')
        row=[]
        for law,L in [('raw',1),('orbit5',5)]:
            z=encode(paths(3840//L,s+400,.06,1.,law),kind='slim')
            w=fit(z,norm,law,.3,s+9000,steps=60,rows=480)
            if j==0:
                with np.load(ROOT/'angular'/'full_00.npz') as f:
                    for i,u in enumerate(w):assert np.max(abs(u-f[f'net__{law}__{i}']))<1.e-12
                    assert np.max(abs(norm[0]-f['mean']))<1.e-12
            row.append(w)
        heads.append((norm,row))
    return heads
def outputs(x,heads):
    H=representation(x,kind='slim')
    pred=[handcrafted(x)['cross']]
    for norm,w in heads:
        pred.extend([forward(H,m,norm) for m in w])
    return np.stack(pred,axis=-1)
def histories(n,seed,stress=False,cheap=False):
    p=params(n,seed,stress)
    if cheap:
        z=low_path(p,*low_independent(p,seed+1,.06),.06,'avg')
    else:z=levels.high(p,seed+1,.06,11,False)[0]
    return z+noise(p,seed+2,12)
def learn(heads):
    y=outputs(histories(16384,220000000,cheap=True),heads)
    b=y.mean(0).real.clip(min=0)
    v=(abs(y-b)**2).mean(0)
    return b,v
def calibration():
    heads=detectors()
    mean,var=learn(heads)
    s=dict(mu=mean,variance=var)
    print('detectors ready',flush=True)
    for j,tag in enumerate(('std','stress')):
        parts=[]
        for b in range(64):
            x=np.concatenate([histories(512,221000000+1000000*j+100*(8*b+i),bool(j)) for i in range(8)])
            parts.append(outputs(x,heads))
        vals=np.stack(parts)
        for n in SIZES:
            z=vals.reshape(-1,n,vals.shape[-1]).sum(1)
            c=2.*abs(z)*mean/var
            direct=z.conj()/np.maximum(abs(z),1.e-15)
            bayes=direct*i1e(c)/i0e(c)
            for mode,data in [('unit',direct),('shrink',bayes)]:
                for kind,y in [('manual',data[:,:1]),('raw',data[:,1::2]),('orbit5',data[:,2::2])]:
                    s[f'{tag}__{mode}__{kind}__{n}']=y
        print(tag,'ready',flush=True)
    np.savez_compressed(ROOT/'phase_calibration.npz',**s)
def vectors(z):
    return np.stack([2*z.real,2*z.imag,-z.real**2,-2*z.real*z.imag,-z.imag**2],axis=-1)
def estimate(C,z,draws=1000,seed=225000000):
    # C shape (12,256,4,5) and z shape (groups,detectors). Average over all independent pairs.
    B=C.mean(2);D=vectors(z)
    c=B.mean((0,1));d=D.mean((0,1))
    v=c@d
    # First-order projected variance by training seeds, target blocks, calibration groups and detectors.
    terms=[]
    for A,b in [(B,d),(D,c)]:
        for axis in (1,0):
            x=A.mean(axis)@b
            if len(x)>1:terms.append(x.var(ddof=1)/len(x))
    se=np.sqrt(sum(terms));h=student.ppf(.975,min(len(B),len(z))-1)*se
    return v,v-h,v+h
def report():
    rows=[]
    with np.load(ROOT/'phase_calibration.npz') as f:
        for env in ('std','stress'):
            with np.load(ROOT/f'readout_{env}.npz') as q:
                base=q['base'].mean()
                C=q['band_L5']
                g=gain(C,1.).mean()
                blind=-.5*(C[...,2]+C[...,4]).mean()
                for mode in ('unit','shrink'):
                    for typ in ('manual','raw','orbit5'):
                        for n in SIZES:
                            x=f[f'{env}__{mode}__{typ}__{n}']
                            v,lo,hi=estimate(C,x)
                            assert abs(x).max()<1+1.e-10
                            assert abs((C.mean((0,1,2))@vectors(x).mean((0,1)))-v)<1e-12
                            rows.append(dict(env=env,mode=mode,method=typ,n=n,groups=len(x),detectors=x.shape[1],
                                base=base,known_gain=g,blind_gain=blind,cosreal=x.real.mean(),mag=abs(x).mean(),
                                gain=v,low=lo,high=hi,recovered=v/g,mse=base-v,
                                independent_offset_gain=blind*(abs(x)**2).mean()))
                            if mode=='shrink' and typ=='orbit5':
                                print(env,n,round(v,7),round(v/g,3),round(g,7),round(blind,7))
    save('phase_calibration',rows)
if __name__=='__main__':
    if '--table' not in sys.argv:calibration()
    if (ROOT/'readout_stress.npz').exists():report()
