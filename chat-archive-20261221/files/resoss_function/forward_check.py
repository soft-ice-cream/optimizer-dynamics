"""Independent forward covariance using original parameter coordinates, and CPU path replay."""
from spectrum import *
def check(task,r,t,runfull):
    key=f'{task}_{r}_{t}.npz'
    with np.load(OUT/('s_'+key))as a:
        eta=float(a['eta'])
        U,V,vu,vv=[a[k]for k in ('U','V','vU','vV')]
    (x,y),_,_=split(task,r);n=len(x)
    with np.load(OUT/('random_'+key))as q:
        p=q['random'];norm=q['norm']
    rng=np.random.default_rng(77200000+task*100000+r*1000+t)
    u=rng.random((256,B));ids=rng.integers(n,size=(L,256,B))
    ids[0]=np.searchsorted(np.cumsum(p),u)
    A,C=U,V
    vals=[]
    for j,index in enumerate(ids[:,0]):
        w=1./B if j else 1./(n*B*p[index,None])
        h,_,_,d=forward(task,x[index],y[index],A,C)
        ga,gc=grad(x[index],h,w*d,C)
        vu=MOM*vu-eta*ga;vv=MOM*vv-eta*gc
        A=A+vu;C=C+vv
        vals.append(score(task,forward(task,x,y,A,C)[1],y)[0])
    with np.load(OUT/('pair_'+key))as q:err=abs(vals-q['random'][:,0]).max()
    assert err<1.e-5
    print(task,r,t,'real path max error',err,flush=True)
    if not runfull:return
    G,Z,_=build(task,x,y,U,V)
    c=y.shape[1];P=G.shape[1]
    Z3=Z.reshape(n,c,P)
    H=Z.T@Z/n
    I=np.eye(P)
    A=np.block([[I-eta*H,MOM*I],[-eta*H,MOM*I]])
    D=eta**2/(B*n**2)*G.T@((1./norm-1./p)[:,None]*G)
    S=np.tile(D,(2,2))
    delta=0.
    for h in range(L):
        xx=S[:P,:P]
        delta+=np.sum(H*xx)/(2*L)
        if h+1==L:break
        inner=(Z@xx).reshape(n,c,P)@Z3.transpose(0,2,1)
        moment=Z.T@(inner@Z3).reshape(-1,P)/n
        S=A@S@A.T+eta**2/B*np.tile(moment-H@xx@H,(2,2))
    row=next(i for i in load('random_cov') if (int(i['task']),int(i['r']),int(i['t']))==(task,r,t))
    back=float(row['norm'])-float(row['random'])
    print('forward/back',delta,back,abs(delta-back),flush=True)
    assert abs(delta-back)<1e-9
if __name__=='__main__':
    for task in [1,2,0]:
        check(task,0,stepcount(task)//3,task!=0 or 'full'in sys.argv)
