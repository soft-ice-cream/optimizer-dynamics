"""Evaluate frozen algorithms. Conditional risk is scored only after making predictions."""
from update import *
import time,json,csv
PANELS=['exact','continuous','mirror']
R=48
def write(name,rows):
    with (OUT/f'{name}.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)

def score(z,y,ref):
    out=np.concatenate([z,ref[:,None]],1)
    b=out[:,[0]]
    gain=(out-b)*(out+b-2*ref[:,None])
    realized=(out-y[:,None])**2
    cumul=np.cumsum(gain-BETA[None,:,None],axis=2)
    n=np.arange(1,H+1)[None,None,:]
    return dict(mse=realized.mean(2),end=realized[:,:,-1],conditional=gain.mean(2),
                fail=(cumul.max(2)>1e-8),excess=(cumul/n).max(2),
                cost=(out-b).__abs__().mean(2),
                worse=(realized.mean(2)>realized[:,[0]].mean(2)+1e-8),
                rarely=np.maximum(0.,realized.mean(2)-realized[:,[0]].mean(2))),out

def run():
    plans_by_pos=[bank(p) for p in POS]
    design=[]
    for name in PANELS:
        ss=scenarios(name)
        data={};started=time.perf_counter()
        reject=np.zeros((len(ss),len(POS),4,R),bool)
        size=np.zeros((len(ss),len(POS),H))
        time_loss=np.zeros((len(ss),len(POS),len(KEYS),H))
        move=np.zeros_like(size)
        for i,(q,cuts,seed) in enumerate(ss):
            raw=simulate(q,cuts,seed,R)
            regime=np.repeat(np.arange(4),R)
            design.append(dict(panel=name,id=i,seed=seed,scale1=q[0],scale2=q[1],rho=q[2],noise=q[3],
                               switch1=cuts[1],switch2=cuts[2]))
            for j,pos in enumerate(POS):
                post=-pos if name=='mirror' else pos
                a,pre,y=observations(raw,pos,name=='mirror')
                z,d,ll=estimate(a,pre,pos,plans_by_pos[j],True)
                true=reference(a,pre,pos,post,q,cuts)
                s,out=score(z,y,true)
                if name=='exact':
                    lh=ll[np.arange(len(a)),4*i+regime]
                    rej=np.any(lh[:,1:]<=d[:,1],axis=1)
                    # Also test elimination at the full-prefix stage.
                    from scipy.special import logsumexp
                    rej|=lh[:,0]<=logsumexp(ll[:,:G,0],axis=1)-np.log(G)+np.log(ALPHA)
                    reject[i,j]=rej.reshape(4,R)
                    for k in (5,6,7,8,10): assert not np.any(s['fail'][:,k]&~rej)
                    assert not s['fail'][:,9].any()
                for k,v in s.items():
                    if k not in data:data[k]=np.zeros((len(ss),len(POS),4,R,len(KEYS)),np.float32)
                    data[k][i,j]=v.reshape(4,R,-1)
                size[i,j]=d[:,0,:].mean(0)
                move[i,j]=np.mean(d[:,2,:]>1.e-8,axis=0)
                time_loss[i,j]=((out-y[:,None])**2).mean(0)
                if i==0 and j in (0,2,4,5):
                    np.savez_compressed(OUT/f'case_{name}_{j}.npz',y=y[::R],z=out[::R],live=d[::R,0],
                                         aux=a[::R],pre=pre[::R])
            if i%6==5: print(name,i+1,round(time.perf_counter()-started,1),flush=True)
        np.savez_compressed(OUT/(name+'.npz'),**data,size=size,move=move,
                       time_loss=time_loss,reject=reject if name=='exact' else np.array([]))
        print(name,list(zip(KEYS,np.round(data['mse'].mean((0,1,2,3)),4).tolist())),flush=True)
    write('design',design)
if __name__=='__main__':run()
