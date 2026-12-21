"""External rotation tests and independent checks across three neural losses."""
from orientation import *
import harmonic_net as hn
import group_kernels as kg
from orbit_test import SETTINGS,N
import phase_objectives as po
import paired_stats as ps
REPS=20
def train(i,j):
    name,eps,lam,n=SETTINGS[i]
    seed=250000000+1000000*i+30000*j
    norm=normalizer(seed+50,eps,'slim')
    models={};times=[]
    g=np.random.default_rng(seed+28)
    for law in g.permutation(['raw','orbit5']):
        t=time.perf_counter()
        z=encode(paths(N//(5 if law=='orbit5' else 1),seed+400,eps,lam,law),kind='slim')
        elapsed=time.perf_counter()-t
        for loss in g.permutation(['square','contrast','von','ridge']):
            t=time.perf_counter()
            if loss=='square':m=fit(z,norm,law,.3,seed+9000,steps=60,rows=480)
            elif loss=='ridge':m=ridge(z,norm,law,reg=.1)
            else:m=po.train(z,norm,seed+9000,loss)
            key=f'{loss}_{law}'
            times.append(dict(case=name,rep=j,env='train',key=key,clock=elapsed+time.perf_counter()-t))
            models[key]=m
    return norm,models,times
def evaluate(X,n,seed,models,norm,device):
    g=np.random.default_rng(seed)
    phase=np.exp(2j*np.pi*g.random((len(X)//n,100,n)));phase[:,0]=1.
    t=time.perf_counter()
    h,f=representation(X,kind='slim')
    pred={key:forward((h,f),m,norm) for key,m in models.items()}
    u=hn.handcrafted(X)
    pred.update(manual=u['cross'],phase2=u['phase_lock2'])
    counts=ps.choices(np.column_stack(list(pred.values())),n,phase**2)[:,1]
    out={k:c for k,c in zip(pred,counts.T)}
    elapsed={'directions':time.perf_counter()-t}
    t=time.perf_counter()
    xx=(f-norm[0])/norm[1]
    # Control memory at n=512.
    parts=[]
    group_block=8 if n>=512 else 128
    for a in range(0,len(phase),group_block):
        r=phase[a:a+group_block]
        idx=slice(a*n,(a+len(r))*n)
        D=kg.kernels(X[idx].reshape(-1,n,12,2),h[idx].reshape(-1,n),xx[idx].reshape(len(r),n,-1),r,device)
        parts.append({k:(u>=u[:,:1]).sum(1).astype('uint8') for k,u in D.items()})
    out.update({k:np.concatenate([d[k] for d in parts]) for k in D})
    elapsed['kernels']=time.perf_counter()-t
    return out,elapsed
def comparisons(name,env,keys):
    if env!='std1':return
    for loss in ('square','contrast','von','ridge'):
        yield loss+'_orbit5',loss+'_raw',loss!='ridge'
    for k in keys:
        if k not in ('square_raw','square_orbit5'):
            yield 'square_orbit5',k,k in ('raw_gaussian','harmonic_gaussian')
def run():
    device='cuda' if kg.torch.cuda.is_available() else 'cpu'
    kg.validate(device)
    records={};clocks=[]
    dst=ROOT/'kernels';dst.mkdir(exist_ok=True)
    for j in range(REPS):
        for i,(name,eps,lam,n) in enumerate(SETTINGS):
            f=dst/f'{name}_{j:02d}.npz'
            t=time.perf_counter()
            if not f.exists():
                norm,m,rt=train(i,j)
                obj={}
                for k in (0,1):
                    s=260000000+10000000*i+400000*j+100000*k
                    X=hs.measured(16384,s,eps,False,bool(k),lam)
                    d,times=evaluate(X,n,s+23000,m,norm,device)
                    env='std'+str(k)
                    obj.update({env+'__'+key:v for key,v in d.items()})
                    rt.extend(dict(case=name,rep=j,env=env,key=key,clock=q) for key,q in times.items())
                obj['time']=json.dumps(rt)
                np.savez_compressed(f,**obj)
            with np.load(f,allow_pickle=False) as obj:
                clocks.extend(json.loads(str(obj['time'])))
                assert len(obj.files)==33
                for k in obj.files:
                    if k=='time':continue
                    env,key=k.split('__')
                    assert len(obj[k])==16384//n
                    records.setdefault((name,env,key),[]).append(obj[k])
            print(j,name,round(time.perf_counter()-t,2),{k:round(float((np.array(v)<=5).mean()),3)
                  for (case,env,k),v in records.items() if case==name and env=='std1' and k in
                ('square_raw','square_orbit5','contrast_orbit5','von_orbit5','harmonic_gaussian','raw_gaussian')},flush=True)
    ps.write_data('kernel',records)
    assert ps.rate_stats('kernel',ps.read_data('kernel'),comparisons)==15
    save('kernel_times',clocks)
if __name__=='__main__':run()
