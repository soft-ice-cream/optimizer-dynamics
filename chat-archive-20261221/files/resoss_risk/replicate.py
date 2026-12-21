from calibrate import draw,generate,cap,METHODS,OUT,TOL,write,np
from scipy.stats import binom
def run():
    cal=draw(72058131,1200)
    p,b=generate(cal)
    limits=cap(p-b[:,None],b,cal['y'],cal['mu'])
    k=int(binom.ppf(.05,1200,.05))
    assert k==48 and binom.cdf(k-1,1200,.05)<=.05 and binom.cdf(k,1200,.05)>.05
    t=draw(82745219,4800)
    p,b=generate(t)
    rows=[];loss={}
    base=((t['y']-b)**2).mean(1)
    loss['base']=base
    for method in ['point288','ledger288']:
        j=METHODS.index(method)
        d=p[:,j]-b
        for variant,lim in zip(('actual','both'),limits):
            loss[method+variant+'_caps']=lim[:,j]
            for rank in [60,k]:
                g=np.sort(lim[:,j])[rank-1]
                mse=((t['y']-b-g*d)**2).mean(1)
                diff=g*d*(g*d-2*(t['mu']-b))
                fail=diff.cumsum(1).max(1)>1e-8
                harm=mse-base>TOL+1e-10
                key=f'{method}_{variant}_{rank}'
                loss[key]=np.stack([mse,harm,fail],1)
                row=dict(method=method,policy=variant,rank=rank,scale=g,mse=mse.mean(),
                        gain=100*(1-mse.mean()/base.mean()),real_harm=harm.mean(),
                        conditional_fail=fail.mean(),either=(harm|fail).mean())
                rows.append(row)
                print(key,*[round(float(v),5) for v in list(row.values())[3:]],flush=True)
    write('replication',rows)
    np.savez_compressed(OUT/'replication.npz',**loss)
if __name__=='__main__':run()
