"""Grouped physical tests for projected response directions. No training on these data."""
from space_fit import *
import calibrated_test as cal
M=1024
B=4096
CASES_POWER=(('half',.06,.5,128),('full',.06,1.,16),('short',.015,1.,128))
KEYS=('trial','rank2','rank3','rank4','rank5','neural2','neural3','exact_direction','side')
COMP=('rank3','rank5','trial','exact_direction','side')
FOLDER=ROOT/'space_scores'
def predict(z,eps,lam,model):
    x=fast_x(z,eps)
    q=unit_system(x,eps)
    def value(w):
        a,b=product(x,w)
        return score(assemble(a,b,x['log']),lam)
    a=[value(w)for w in path(q,pre='rank',steps=4)]
    b=[value(w)for j,w in enumerate(path(q,bank=model)) if j>0]
    g=oracle(z,eps)
    full=score(g,lam)
    g[:,1,0]=x['log']
    return np.column_stack(a+b+[score(g,lam),full])
def evaluate(model,i,j):
    name,eps,lam,n=CASES_POWER[i]
    scores=[]
    for split in range(3):
        seed=1040000000+1000000*i+j*10000+split*1000
        raw=sp.draw(B,seed,eps,lam,'cpu',on=(split==2))['raw']
        v=np.concatenate([predict(z,eps,lam,model) for z in np.split(raw,B//256)])
        assert v.shape==(B,len(KEYS)) and np.isfinite(v).all()
        scores.append(v.reshape(-1,n,len(KEYS)).sum(1))
    return np.stack(scores)
def read_case(name,n):
    data=[]
    for j in range(n*M//B):
        with np.load(FOLDER/f'{name}_{j:02d}.npz',allow_pickle=False) as z:
            assert tuple(z['keys'])==KEYS
            data.append(z['group'])
    v=np.concatenate(data,1)
    assert v.shape==(3,M,len(KEYS))
    return v
def run():
    torch.set_num_threads(1)
    assert all(destination(0,key).exists() for key in PLANS)
    model=load_bank(destination(0,'neural'))
    FOLDER.mkdir(exist_ok=True)
    for i,(name,eps,lam,n) in enumerate(CASES_POWER):
        assert n*M%B==0
        for j in range(n*M//B):
            f=FOLDER/f'{name}_{j:02d}.npz'
            if f.exists():
                with np.load(f,allow_pickle=False) as z:assert z['group'].shape==(3,B//n,len(KEYS))
                continue
            t=time.perf_counter()
            v=evaluate(model,i,j)
            np.savez_compressed(f,keys=KEYS,group=v)
            print(name,j,round(time.perf_counter()-t,2),flush=True)
def summary():
    rows=[];comp=[]
    for name,eps,lam,n in CASES_POWER:
        x,y,z=read_case(name,n)
        k=int(.05*(M+1))
        assert k==51
        q=np.sort(x,0)[-k]
        d=y>q;u=z>q
        t=np.sort(y,0)[-k-1]
        for i,key in enumerate(KEYS):
            r,a,b=cal.wilson(d[:,i]);p,c,e=cal.wilson(u[:,i])
            rows.append(dict(case=name,n=n,key=key,threshold=q[i],false_positive=r,lo0=a,hi0=b,
                         power=p,lo1=c,hi1=e,roc_fpr=(y[:,i]>t[i]).mean(),roc_power=(z[:,i]>t[i]).mean()))
            if key in COMP:
                comp.append(dict(case=name,key='neural3',other=key,primary=1,holm='',
                                 **cal.difference(u[:,KEYS.index('neural3')],u[:,i])))
        print(name,np.round(u.mean(0),4))
    assert ps.adjust(comp)==15
    save('space_power',rows);save('space_power_diff',comp)
if __name__=='__main__':run();summary()
