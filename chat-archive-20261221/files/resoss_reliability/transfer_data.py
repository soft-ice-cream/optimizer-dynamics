"""Cross-system tests for learned modeling. Exact same raw records across networks."""
from physics import *
from scipy.special import expit
from mismatch import params
from compare import write

def signals(d,pos):
    a,r,y=observations(d,pos)
    x,base=features(a,r,pos)
    return x,y.T.astype('f'),base

def features(a,r,pos):
    h=history(a,r,pos)
    b=conditional(h,a,pos,update=False)[0]
    null=conditional(h,a,pos,0)[0]
    u,_,l=conditional(h,a,pos,1)
    v,_,k=conditional(h,a,pos,-1)
    p=expit(l-k)
    avg=v+p*(u-v)
    x=np.zeros((a.shape[1],T,11),np.float32)
    x[:,:,0]=a.T
    x[:,:N,1]=r.T
    x[:,:N,2]=1
    x[:,:,3]=pos
    x[:,N:,4:8]=np.stack([b,null,u,v],axis=2).transpose(1,0,2)
    x[:,N:,8:]=np.stack([np.diff(l,axis=0,prepend=0),np.diff(k,axis=0,prepend=0),2*p-1],2).transpose(1,0,2)
    return x,np.stack([b,null,avg],axis=2).transpose(1,0,2).astype('f')

if __name__=='__main__':
    meta=[]
    for i,(part,count,n) in enumerate([('train',24,64),('val',6,48),('test',12,128),('same',1,512)]):
        rng=np.random.default_rng(214072+i)
        X=[];Y=[];P=[]
        for j in range(count):
            spec=params(*rng.uniform(.92,1.08,2),rng.uniform(.65,.95),rng.uniform(.8,1.5)) if part!='same' else PARS['nominal']
            seed=7108320+1000*i+j
            dr=drivers(seed,n,spec)
            for pos in POS:
                x,y,base=signals(dr,pos)
                X.append(x);Y.append(y);P.append(base)
            meta.append(dict(split=part,index=j,seed=seed,pairs=n,f1=spec[0],f2=spec[1],rho=spec[2],sa=spec[3],sr=spec[4]))
        np.savez(WORK/f'dr_{part}.npz',x=np.concatenate(X),y=np.concatenate(Y),physical=np.concatenate(P))
        print(part,count,n,flush=True)
    write('systems',meta)
