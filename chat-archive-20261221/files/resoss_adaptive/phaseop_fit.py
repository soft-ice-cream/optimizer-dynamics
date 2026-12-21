"""Fit one network per gradient label with matched initialization and batches."""
from phaseop_data import *
from coframe_fit import batchfit,Config,evaluate,standard,ridge,predict_ridge
def training(a,b,cfg,keys,s,device='cuda'):
    X=a['feature']
    names=list(keys)
    target=np.stack([a[k][:cfg.n]for k in names])
    weights=batchfit(X,target,cfg,s,device)
    return dict(zip(names,weights)),{k:evaluate(b['feature'],w)for k,w in zip(names,weights)}
def simple(a,b,n,keys,alpha):
    c={}
    x=standard(a['feature'][:n],c)
    h=standard(b['feature'],c)
    y=np.concatenate([a[k][:n]for k in keys],axis=1)
    w=ridge(x,y,alpha)
    v=predict_ridge(h,w).reshape(len(h),len(keys),14)
    return {k:v[:,j]for j,k in enumerate(keys)}
def scale(v,b):
    target=b['full']
    g=b['gap_full']
    delta=v-target
    loss=inner(delta,delta)-inner(g,g)
    sign=inner(target,target)-inner(g,g)
    excess=inner(v,2.*target-v)
    hard=inner(v,2.*b['raw']-v)
    i=inner(v,target).mean()/max(1.e-30,inner(v,v).mean())
    var=inner(v,v).mean()
    return dict(signal=sign.mean(),loss=loss.mean(),improve=excess.mean(),raw=hard.mean(),
        err=excess.std(ddof=1)/np.sqrt(len(v)),raw_se=hard.std(ddof=1)/np.sqrt(len(v)),
        optimal=i,squared=var,oracle=var*max(0.,i)**2,
        gain1=inner(v[:,:4],2.*target[:,:4]-v[:,:4]).mean(),
        gain2=inner(v[:,4:],2.*target[:,4:]-v[:,4:]).mean())
def cfgs(n=8192):
    return [Config(n=n,width=u,steps=k,l2=l2)for u,k,l2 in [(48,80,.0),(48,240,.0),(48,600,.0),(64,480,.2)]]
def weights(m,i):return ROOT/'phaseop_cache'/f'weights_{m}_{i}.npz'
KEYS=['raw','full','thermal','mixed','micro','microphase','minus_full','minus_raw','heat_full','heat_raw','drift']
def dev(cpu=False):
    if not cpu:
        import torch
        torch.set_num_threads(1)
        print(torch.cuda.get_device_name(),flush=True)
    name='cpu' if cpu else 'gpu'
    rows=[];tic=time.perf_counter()
    for i in (2,6,11,0,1,15,7,10,12,13,14,3,4,5,8,9):
        for m in (2,3,1):
            if not file(m,i).exists():continue
            h=load(file(m,i));a=h['train'];b=h['test']
            output={}
            if cpu:
                out={f'R{l}':simple(a,b,8192,KEYS,l)for l in (.003,.03,.15,.6,2.,8.)}
            else:
                out={}
                for cfg in cfgs():
                    weights0,v=training(a,b,cfg,KEYS,init(m,i)+45990)
                    tag=f'N{cfg.steps}'
                    out[tag]=v
                    output.update({tag+'_'+k:w for k,w in weights0.items()})
                dump(weights(m,i),output)
            summary=[]
            for j,v in out.items():
                for k,w in v.items():
                    summary.append(dict(m=m,i=i,n=8192,model=j,label=k,train=inner(a[k],a[k]).mean(),
                        **scale(w,b)))
            rows.extend(summary)
            save('phaseop_fit_'+name,rows)
            print(m,i,round(time.perf_counter()-tic,2),'%.3g'%summary[0]['signal'],
                  *['%.3g'%max(r['improve']for r in summary if r['label']==k)for k in ('raw','full','micro','microphase')],flush=True)
if __name__=='__main__':dev('cpu'in sys.argv[1:])
