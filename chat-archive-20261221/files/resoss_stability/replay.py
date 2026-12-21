"""Paired nonlinear interventions at the 36 checkpoints; no test split."""
from boundary import *
from probe import fwd,grad,loss,ten
N,T=64,32
METHODS=('fixed','det','single','energy','full','trace','puretrace')
SCALE=2.**np.arange(-10,1.01,.5)
def load(j):
    with (OUT/f'b_{j}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def cont(task,x,y,pars,idx,etas,betas,chunk=8):
    out=[]
    for start in range(0,len(etas),chunk):
        m=len(etas[start:start+chunk])
        U,V,a,b=pars
        e=ten(etas[start:start+m]).repeat_interleave(N)[:,None,None]
        mom=ten(betas[start:start+m]).repeat_interleave(N)[:,None,None]
        for t in range(T):
            X=x[0,idx[t]].repeat(m,1,1)
            Y=y[0,idx[t]].repeat(m,1,1)
            h,z=fwd(X,U,V)
            g,w=grad(task,X,Y,U,V,h,z,1.)
            a=mom*a-e*g
            b=mom*b-e*w
            U,V=U+a,V+b
        out.append(loss(task,fwd(x,U,V)[1],y).view(m,N).double().cpu().numpy())
    return np.concatenate(out)
def main(begin,end):
    tic=time.perf_counter()
    for j in range(begin,end):
        data=load(j);a=data[0]
        assert float(a['beta'])==.9
        key='_'.join(a[z]for z in ('task','r','t'))
        task,old,x,y,params=getstate(key)
        idx=np.random.default_rng(93102900+j).integers(len(x),size=(T,N,B))
        p=[ten(z)[None]for z in params]
        X,Y=ten(x)[None],ten(y)[None]
        base=loss(task,fwd(X,*p[:2])[1],Y).item()
        a['puretrace']=2*B*(1-.9)/float(a['tr'])
        records=[]
        for name in METHODS:
            for scale in SCALE:
                eta=scale*(1 if name=='fixed' else float(a[name]))
                records.append(dict(method=name,scale=scale,eta=eta,beta=.9,ratio=eta/float(a['full'])))
        for mult in (1,2,4):
            for row in data:
                beta=float(row['beta'])
                eta=mult*old*(1-beta)/.1
                records.append(dict(method='matched',scale=mult,eta=eta,beta=beta,ratio=eta/float(row['full'])))
        scores=cont(task,X,Y,p,ten(idx,torch.long),[r['eta']for r in records],[r['beta']for r in records])
        for w,z in zip(records,scores):
            val=np.nan_to_num(z/base,nan=1e6,posinf=1e6,neginf=1e6)
            norm=np.minimum(val,1e6)
            assert norm.min()>=-1e-5
            w.update(j=j,task=task,split=int(a['r']),t=int(a['t']),phase=j%3,old=old,base=base,
                     mean=norm.mean(),median=np.median(norm),se=norm.std(ddof=1)/np.sqrt(N),
                     double=(val>2).mean(),capped=int((val>=1e6).sum()))
        save(OUT/f'r_{j}.csv',records)
        np.savez(OUT/f'loss_{j}.npz',loss=scores,idx=idx,base=base)
        print(j,key,'elapsed',round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
