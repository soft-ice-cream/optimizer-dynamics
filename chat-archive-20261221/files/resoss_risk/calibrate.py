"""Post-hoc question, fresh trajectories. Rank calibration of update magnitudes."""
from trials import *
TOL=.02
TESTN=2400
CALN=1200
METHODS=['bank144','point144','ledger144','bank288','point288','ledger288','gru','enhanced']
def draw(seed,n):
    rng=np.random.default_rng(seed)
    par=rng.uniform([.92,.92,.65,.8],[1.08,1.08,.95,1.5],size=(n,4))
    pos=rng.choice(POS,n)
    mirror=rng.integers(0,2,n).astype(bool)
    post=np.where(mirror,-pos,pos)
    kind=rng.integers(0,4,n)
    cut=np.choose(kind,[np.zeros(n,int),rng.integers(1,48,n),rng.integers(48,96,n),np.full(n,H)])
    f,q,p,sa,sr=[np.stack(v) for v in zip(*(model(tuple(th),1) for th in par))]
    qm=np.stack([model(tuple(th),-1)[1] for th in par])
    perm=[0,2,1,3]
    def ch(x):return np.linalg.cholesky(x[:,perm,:][:,:,perm])[:,perm,:]
    def mv(M,x):return np.einsum('bij,bj->bi',M,x)
    wp=ch(q);wm=ch(qm)
    state=mv(ch(p),rng.normal(size=(n,4)))
    x=np.zeros_like(state);ft=f.transpose(0,2,1)
    a=np.zeros((n,N+H));pre=np.zeros((n,N))
    y=np.zeros((n,H));mu=y.copy()
    for j in range(N+H):
        right=pos if j<N else post
        if j>0:
            flipped=(j>=N+cut)[:,None,None]
            state=mv(f,state)+mv(np.where(flipped,wm,wp),rng.normal(size=(n,4)))
            p=f@p@ft+np.where(flipped,qm,q)
            x=mv(f,x)
        a[:,j]=state[:,0]+right*state[:,1]+sa*rng.normal(size=n)
        cross=p[:,:,0]+right[:,None]*p[:,:,1]
        v=cross[:,0]+right*cross[:,1]+sa*sa
        inn=a[:,j]-x[:,0]-right*x[:,1]
        x+=cross*(inn/v)[:,None]
        p-=cross[:,:,None]*cross[:,None,:]/v[:,None,None]
        if j<N:
            pre[:,j]=state[:,1]+sr*rng.normal(size=n)
            cross=p[:,:,1].copy()
            v=cross[:,1]+sr*sr
            x+=cross*((pre[:,j]-x[:,1])/v)[:,None]
            p-=cross[:,:,None]*cross[:,None,:]/v[:,None,None]
        else:
            y[:,j-N]=state[:,1];mu[:,j-N]=x[:,1]
    return dict(pos=pos,mirror=mirror,cut=cut,par=par,a=a,pre=pre,y=y,mu=mu)

def generate(d):
    # Only a, pre and pos are accessed before the scoring step.
    first=np.empty((len(d['pos']),len(METHODS),H));b=np.empty_like(d['a'][:,:H])
    for pos in POS:
        old=bank(pos)
        other=plans(pos,GRID,-pos)
        ix=np.where(d['pos']==pos)[0]
        for start in range(0,len(ix),96):
            take=ix[start:start+96]
            a,pre=d['a'][take],d['pre'][take]
            m,ll=track(a,pre,pos,pos,*old)
            def call(m,l):
                z,_=actions(np.ascontiguousarray(m.transpose(0,2,1)),np.ascontiguousarray(l.transpose(0,2,1)),ALPHA)
                return z[:,[4,5,6]]
            b[take]=m[:,G+1]
            first[take,:3]=call(m,ll)
            alt,v=track(a,pre,pos,-pos,*other)
            big=np.concatenate((m[:,:G],alt,m[:,G:]),axis=1)
            log=np.concatenate((ll[:,:G],v,ll[:,G:]),axis=1)
            first[take,3:6]=call(big,log)
            for k,net in enumerate(('raw','evidence')):
                first[take,6+k]=run_nn(a,pre,pos,m,ll,net)
    return first,b

def cap(d,b,y,mu):
    # d [sample,method,time]. gamma*d is the proposed correction.
    A=np.cumsum(d*d,axis=2)
    real=np.sum(d*(y-b)[:,None],axis=2)
    end=A[:,:,-1]
    # Positive root of gamma^2 A - 2 gamma B <= H*TOL.
    root=np.sqrt(real**2+end*H*TOL)
    actual=np.where(end==0,1.,(root+real)/np.maximum(end,1e-300)).clip(0,1)
    coeff=np.cumsum(d*(mu-b)[:,None],axis=2)
    g=np.divide(2*coeff,A,out=np.ones_like(A),where=A>0)
    conditional=g.min(2).clip(0,1)
    return actual,np.minimum(actual,conditional)

def scale(d,b,y,mu):
    k=int(.05*(len(b)+1))
    x=cap(d,b,y,mu)
    return dict(full=np.ones(d.shape[1]),actual=np.sort(x[0],axis=0)[k-1],both=np.sort(x[1],axis=0)[k-1])

def report(d,b,correct,scales):
    rows=[];saved={}
    ref=d['y']-b
    mse0=(ref**2).mean(1)
    saved['baseline']=mse0
    print('open',mse0.mean())
    for col,factor in scales.items():
        dv=correct*factor[None,:,None]
        s=((ref[:,None]-dv)**2).mean(2)
        extra=(dv*(dv-2*(d['mu']-b)[:,None])).cumsum(2)
        worst=np.max(extra,axis=2)
        harm=s-mse0[:,None]>TOL+1e-10
        fail=worst>1e-8
        saved[col+'_mse']=s
        saved[col+'_excess']=worst
        for k,method in enumerate(METHODS):
            def avg(mask):return float(s[mask,k].mean())
            row=dict(method=method,policy=col,scale=factor[k],mse=s[:,k].mean(),
                gain=100*(1-s[:,k].mean()/mse0.mean()),real_harm=harm[:,k].mean(),
                conditional_fail=fail[:,k].mean(),either=(harm[:,k]|fail[:,k]).mean(),
                normal=avg(~d['mirror']),mirror=avg(d['mirror']),worse=(s[:,k]>mse0+1e-10).mean())
            rows.append(row)
            print(method,col,*[round(float(row[k]),4) for k in ['scale','mse','gain','real_harm','conditional_fail','either']])
    write('calibration',rows)
    np.savez_compressed(OUT/'calibration_test.npz',**saved,mirror=d['mirror'],pos=d['pos'],cut=d['cut'],
                        par=d['par'],truth=d['y'].astype('f'),mu=d['mu'].astype('f'),
                        open_trace=b.astype('f'),primary=correct[:,5].astype('f'))

def main():
    c=draw(34103715,CALN)
    raw,b=generate(c)
    dx=raw-b[:,None]
    factors=scale(dx,b,c['y'],c['mu'])
    np.savez_compressed(OUT/'calibration_fit.npz',**factors,actual_caps=cap(dx,b,c['y'],c['mu'])[0],
                        both_caps=cap(dx,b,c['y'],c['mu'])[1])
    print('scales',factors,flush=True)
    t=draw(1559310007,TESTN)
    raw,b=generate(t)
    report(t,b,raw-b[:,None],factors)
if __name__=='__main__':main()
