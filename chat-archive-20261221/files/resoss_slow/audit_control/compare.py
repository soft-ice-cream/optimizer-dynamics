"""Matched train-start diagnostic, timing, and paired conditional variance."""
from cartesian import *
import json, argparse,time
from generate import simulate
import control
from deterministic import trajectory
from piecewise import shift
def diagnose(n=96,copies=384,offset=0,seed=522710):
    with np.load(WORK/'hidden_train.npz') as f:
        loc=slice(offset,offset+n)
        clean=f['clean'][loc,H-1]
        par={k:np.repeat(f[k][loc],copies,axis=0) for k in f.files if k!='clean'}
    z=np.repeat(clean,copies,axis=0).astype(complex)
    par.update(q=np.sqrt(2.)*z.real,p=-np.sqrt(2.)*z.imag)
    def reset():return normals(par,seed,seed+1,0,9)
    g,noise=reset()
    start=time.perf_counter()
    data=simulate(par,seed,frames=9)
    total=time.perf_counter()-start
    y=labels(data[:,GRID]+noise)
    start=time.perf_counter()
    aux=control.surrogate(par,z,g,noise)
    tc=time.perf_counter()-start
    g,noise=reset()
    start=time.perf_counter()
    aux['cartesian']=surrogate(par,z,g,noise)
    ta=time.perf_counter()-start
    times=dict(full=total,control=tc,cartesian=ta)
    for step in (8,32):
        key='skeleton%d'%step
        start=time.perf_counter()
        # Same initial states repeated for independent pathwise draws.
        sk=trajectory({k:v[::copies] for k,v in par.items()},z[::copies],steps=step)
        times['trajectory'+str(step)]=time.perf_counter()-start
        g,noise=reset()
        aux[key]=surrogate(par,z,g,noise,trajectory=np.repeat(sk,copies,axis=0))
    # Exploratory combination, chosen after observing the group diagnostics on starts 0...95.
    aux['switch']=tuple(np.where(par['shared'][:,None,None],coupled,free)
        for coupled,free in zip(aux['skeleton8'],aux['cartesian']))
    for step,full in ((0,True),(8,True),(0,False),(8,False)):
        key=('stepwise' if full else 'recursive')+str(step)
        g,noise=reset()
        start=time.perf_counter()
        aux[key]=(shift(par,data if full else z,g,noise,sksteps=step),0.)
        times[key]=time.perf_counter()-start
    print('Times',times,flush=True)
    A,B,C=aux['avg'][0].transpose(2,0,1)
    q0=(C-B*A.conj())/np.maximum(1.-abs(A)**2+.02,.02)
    d0=B-q0*A
    def bystate(x):return x.reshape(n,copies,*x.shape[1:])
    def diag(x):return bystate(x).var(1,ddof=1)
    cvvar=diag(y+aux['avg'][0]-aux['avg'][1])
    ls=[]
    estimates={}
    for label,(mu,draw) in [('plain',(0.,0.)),*aux.items()]:
        v=y+mu-draw
        diff=bystate(v-y)
        std=np.sqrt((diff.var(1,ddof=1)/copies).sum(0))/n
        check=float(abs(diff.mean((0,1))/np.where(std>1.e-12,std,1.)).max())
        assert check<5.5,(label,check)
        var=diag(v)
        estimates[label]=var.mean((1,2))
        grad=diag(control.gradient(v,d0,q0))
        groups={}
        for sh in (False,True):
            for nl in (False,True):
                ix=(par['shared'][::copies]==sh)&(par['nonlinear'][::copies]==nl)
                if not ix.any(): continue
                groups[f'shared{int(sh)}_coupled{int(nl)}']=dict(n=int(ix.sum()),
                    var=float(var[ix].mean()),grad=float(grad[ix].mean()),
                    times_better_than_avg=int((var[ix].mean((1,2))<cvvar[ix].mean((1,2))).sum()))
        print(label, 'var %.6g grad %.6g check %.3f'%(var.mean(),grad.mean(),check),
              [round(x['var'],6) for x in groups.values()],flush=True)
        ls.append(dict(label=label,var=var.mean(),by_h=var.mean((0,2)).tolist(),by_moment=var.mean((0,1)).tolist(),
            grad=grad.mean(),check=check,groups=groups))
    # Cluster by initial condition; repeated noise paths, moments and lags are not replications.
    contrasts=[]
    g=np.random.default_rng(seed+2)
    B=20000
    tally=g.multinomial(n,np.full(n,1/n),size=B).astype(float)
    samples={name:tally@v/n for name,v in estimates.items()}
    for a,b in (('cartesian','avg'),('skeleton8','cartesian'),('recursive8','avg'),
                ('recursive8','skeleton8'),('recursive8','recursive0'),('stepwise8','recursive8')):
        x=estimates[a];y0=estimates[b]
        point=x.mean()/y0.mean()
        ci=np.quantile(samples[a]/samples[b],[.025,.975])
        contrasts.append(dict(model=a,baseline=b,n=n,n_boot=B,ratio=float(point),interval=ci.tolist(),
            median_ratio=float(np.median(x/y0)),wins=int(np.sum(x<y0))))
    return dict(n=n,copies=copies,offset=offset,dyn_seed=seed,times=times,metrics=ls,contrasts=contrasts)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--quick',action='store_true')
    a.add_argument('--additional',action='store_true')
    args=a.parse_args()
    if args.quick:result=diagnose(32,128)
    else:
        result=diagnose(192,96,1024,589421) if args.additional else diagnose()
        name='replicate.json' if args.additional else 'comparison.json'
        (Path(__file__).parent/name).write_text(json.dumps(result,indent=2))
