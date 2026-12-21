"""Train and validate the physical-phase readout on original (not selected) prediction records."""
from phase_readout import *
from confirm_test import compare
REPS=12
N=10240
ARMS=[(k,l,v) for k in ('band','stochastic') for l,v in ((1,1),(4,1),(5,1),(1,5))]
def key(k,l,v):return f'{k}_L{l}'+('_x5' if v>1 else '')
def train():
    data={};times=[]
    rng=np.random.default_rng(199001000)
    for j in range(REPS):
        for i in rng.permutation(len(ARMS)):
            k,l,v=ARMS[i]
            start=time.perf_counter()
            M=0.;g=0.
            for b in range(v):
                x,y=simulate(N//l,200000000+j*100000+b*100,l,k)
                base=np.concatenate([reference(z) for z in np.array_split(x,10)])
                C,h=normal(angular(x,'rich'),y,base)
                M+=C/v;g+=h/v
            name=key(k,l,v)
            data.setdefault(name,[]).append(solve(M,g,.03))
            if k=='stochastic':data.setdefault(name+'_reg3',[]).append(solve(M,g,3.))
            times.append(dict(rep=j,method=name,n=N*v,seconds=time.perf_counter()-start))
        save('readout_times',times)
        print('readout fitted',j,flush=True)
    np.savez_compressed(ROOT/'readout_weights.npz',**{k:np.stack(a) for k,a in data.items()})
def components(M,g,w):
    # Coefficients for a calibration factor (r+is): positive harmonic times r+is, negative times r-is.
    z=w.reshape(len(w),4,-1)
    signs=np.tile(np.repeat([1.,-1.],z.shape[-1]//4),2)
    p=np.stack([z,z*(1j*signs)],axis=-2)
    cross=((p.conj()@g[None,...,None])[...,0]).real
    norm=((p.conj()@M)@p.swapaxes(-1,-2)).real
    return np.concatenate((cross,norm[...,0,:],norm[...,1,1:]),axis=-1)
def matrices(D,y,b):
    n=len(D)
    A=y[:,:,0];r=residual(b,y)[:,:,1:]
    C=D.conj().T@D/n
    M=[];g=[]
    for j in range(4):
        q=D.conj().T@(A[:,[j]]*D)/n
        M.append(np.block([[C,q],[q.conj().T,C]]))
        g.append((D.conj().T@r[:,j]/n).T.reshape(-1))
    return np.stack(M),np.stack(g)
def gain(c,v):
    # c has trailing dimension [2 linear, K00,K01,K11]. No covariate/target information enters v.
    r,s=v.real,v.imag
    return 2*r*c[...,0]+2*s*c[...,1]-r*r*c[...,2]-2*r*s*c[...,3]-s*s*c[...,4]
def direct_error(x,y,b,w,c):
    D=angular(x,'rich')
    ref=loss(b,y)
    errs=[]
    for beta in [0.,.27,1.35]:
        rotation=np.array([np.exp(-.19j),np.exp(1j*(beta-.38))])
        measured=x*rotation
        obs=y.copy()
        d=angular(measured,'rich')
        assert abs(reference(measured)-b).max()<1.e-9
        for cal in (1.,np.exp(-2j*beta),.6*np.exp(.43j)):
            half=d.shape[1]//2
            dim=d*np.r_[np.full(half,cal),np.full(half,np.conj(cal))]
            z=b+apply(dim,w)
            a,u,C=obs.transpose(2,0,1)
            err=abs(z[:,:,0]+z[:,:,1]*a-u)**2
            truth=(ref-err).mean(0)
            model=gain(c,np.exp(2j*beta)*cal)
            errs.append(abs(model-truth).max())
    return max(errs)
def evaluate():
    with np.load(ROOT/'readout_weights.npz',allow_pickle=False) as f:
        W=dict(f)
    allW=np.concatenate(list(W.values()))
    result={}
    for k,env in enumerate(('std','stress')):
        baseline=[];comps=[];checks=[]
        for j in range(256):
            x,y=real(512,210000000+k*1000000+100*j,bool(k))
            D=angular(x,'rich');b=reference(x)
            M,g=matrices(D,y,b)
            c=components(M,g,allW)
            baseline.append(loss(b,y).mean(0))
            comps.append(c)
            if j in (0,127,255):
                checks.append(direct_error(x,y,b,W['band_L5'][0],c[list(W).index('band_L5')*REPS]))
            if (j+1)%64==0:print(env,j+1,flush=True)
        assert max(checks)<1.e-10,checks
        result[env]=max(checks)
        C=np.stack(comps,axis=1)
        np.savez_compressed(ROOT/f'readout_{env}.npz',base=np.array(baseline),
              **{a:C[i*REPS:(i+1)*REPS] for i,a in enumerate(W)})
    record('readout_check',result)
def report():
    rows=[];pairs=[]
    for env in ('std','stress'):
        with np.load(ROOT/f'readout_{env}.npz') as f:
            base=f['base'][None]
            w={k:f[k] for k in f.files if k!='base'}
        score={'frozen':base}
        for k,c in w.items():
            score[k]=base-gain(c,1.)
        for name,u in score.items():
            rows.append(dict(test=env,method=name,mse=u.mean(),gain=base.mean()-u.mean(),
                relative=1-u.mean()/base.mean(),**{'h'+str(h):(base-u).mean((0,1))[i] for i,h in enumerate(GRID)}))
            for alt,v in score.items():
                if name!=alt:pairs.append(dict(test=env,method=name,ref=alt,**compare(u,v)))
    save('readout_scores',rows);save('readout_differences',pairs)
    for z in rows:
        if 'reg' not in z['method']:print(z['test'],z['method'],round(z['mse'],7),round(100*z['relative'],4))
if __name__=='__main__':
    if '--table' not in sys.argv:
        if '--eval' not in sys.argv:train()
        evaluate()
    report()
