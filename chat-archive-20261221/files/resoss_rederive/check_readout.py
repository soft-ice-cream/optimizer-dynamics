"""Independent CPU PyTorch check of the 7044-parameter Jacobian, test risk and readout."""
from readout import *
from confirm import gram_slices
import json, tempfile,subprocess
def check():
    seed=9191;n=19
    p=gen.setup(n,seed);z=gen.simulate(p,seed+1)
    rng=np.random.default_rng(seed+2)
    obs=z+p['sigma'][:,None]*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
    d,g,x,a,tape=context(obs[:,:12],cache=True)
    G=gram_slices(d,g,tape)
    f=encode(obs[:,:12],obs[:,11+np.array(GRID),0])
    with tempfile.TemporaryDirectory() as temp:
        data=Path(temp)/'arrays.npz'
        np.savez(data,d=d,g=g,gram=G,aligned=f['aligned'],time=f['time'],**{'w_'+k:v for k,v in W.items()})
        exe=sys.argv[1] if len(sys.argv)>1 else sys.executable
        err=json.loads(subprocess.check_output([exe,'-B',str(Path(__file__).with_name('torch_check.py')),str(data)],text=True))
    evaluate_readout(err,obs,d,g,x,a,seed,n,rng)
def evaluate_readout(err,obs,d,g,x,a,seed,n,rng):
    M=labels(obs[:,11+np.array(GRID)])*a
    X,Y,C=M.transpose(2,0,1)
    l=fit_map(x)
    w=fit(M[:,None],d,g,l)
    acc=d+g*X-Y
    r=x.reshape(-1,33);U=np.concatenate([r,r*X.reshape(-1,1)],1)
    pre=r.T@r/len(r)+.002*np.eye(33)
    ref=-.5*np.linalg.solve(np.kron(np.eye(2),pre),U.conj().T@acc.ravel()/len(r))
    err['training']=float(abs(w[0]-ref).max())
    w2=np.concatenate([w, .1*(rng.normal(size=(4,66))+1j*rng.normal(size=(4,66)))])
    y=abs(acc.ravel()+w2@U.T)**2
    err['score']=float(abs(y.mean(1)-score(w2,design(n,seed,test=True))[0]).max())
    print(err)
    assert max(err.values())<1.e-11
    (ROOT/'results'/'readout.json').write_text(json.dumps(err,indent=2))
if __name__=='__main__':check()

