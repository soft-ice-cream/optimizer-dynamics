"""Independent U statistics and leave-one-block-out estimates.
Only keep the small statistics needed to replay all methods, including subgroup cross products."""
from systems import *
BANK=('avg','band','d3','band3','undamped','none')
B=256
N=512
def all_u(x,y):
    """Return full sample then all leave-one-out off-diagonal inner-product averages."""
    n=len(x);a=x.sum(0);b=y.sum(0)
    diag=inner(x,y)
    z=a@b-diag.sum()
    loo=z-x@b-y@a+2*diag
    r=np.r_[z/(n*(n-1)),loo/((n-1)*(n-2))]
    assert abs(r[1:].mean()-r[0])<1e-11
    return r
def stats(h,l,groups):
    v=h-l
    a,b,c=inner(h,h),inner(l,l),inner(h,l)
    means=[];S=[]
    for mask in groups:
        n=int(mask.sum());assert n>1
        x=h[mask].mean(0);y=l[mask].mean(0)
        hh,ll,kk=[(q[mask].sum()-n*s)/(n-1.) for q,s in zip([a,b,c],[x@x,y@y,x@y])]
        means.append(x-y)
        S.append([n,hh,ll,kk,hh+ll-2*kk])
    return S,means
def validate(tag,idx):
    eps,stress=CASES[tag]
    net.select('old')
    mu=np.empty((len(BANK),5,B,7044))
    s=np.empty((len(BANK),5,B,5))
    start=time.perf_counter()
    for b in range(B):
        seed=16000000+100000*idx+b*100
        p=params(N,seed,stress)
        e=noise(p,seed+2,12)
        x,rec=high(p,seed+1,eps,H,True)
        y=future(p,x[:,-1],seed,eps,'step')
        gh=net.gradient((x+e,y),True)
        wr=couple(p,rec,eps)
        k=2*p['nonlinear'].astype(int)+p['shared'].astype(int)
        groups=[np.ones(N,bool)]+[k==i for i in range(4)]
        for i,method in enumerate(BANK):
            z,f=coarse(p,wr,eps,method)
            gl=net.gradient((z+e,f),True)
            if b==0:
                err=max(abs(gh.mean(0)-net.gradient((x+e,y))).max(),abs(gl.mean(0)-net.gradient((z+e,f))).max())
                assert err<1e-11,err
            s[i,:,b],mu[i,:,b]=stats(gh,gl,groups)
        if (b+1)%32==0:print(tag,b+1,'seconds',round(time.perf_counter()-start,1),flush=True)
    q=np.empty((len(BANK),5,5,B+1))
    for i,method in enumerate(BANK):
        for j in range(5):
            for k in range(j+1):
                q[i,j,k]=q[i,k,j]=all_u(mu[i,j],mu[i,k])
        assert abs(q[i,0,0,0]-u2(mu[i,0]))<1e-11
    assert np.isfinite(s).all() and np.isfinite(q).all()
    np.savez_compressed(ROOT/('bank_'+tag+'.npz'),traces=s,inner=q,methods=BANK,seeds=16000000+100000*idx+100*np.arange(B))
def se(v):
    """Delete-block jackknife. Includes a full sample at 0."""
    return np.sqrt((len(v)-2)*v[1:].var(axis=0))
def bank(tag):
    with np.load(ROOT/('bank_'+tag+'.npz')) as z:
        assert tuple(z['methods'])==BANK
        x=z['traces'];g=z['inner']
    s=x.sum(2,keepdims=True)
    m=np.concatenate((s/B,(s-x)/(B-1)),axis=2)
    return m,g
def summarize():
    report=[]
    for tag in CASES:
        m,g=bank(tag)
        for i,mode in enumerate(BANK):
            for j in range(5):
                q=g[i,j,j];h,l,k,v=m[i,j,0,1:]
                report.append(dict(case=tag,mode=mode,sector=j,count=int(round(m[i,j,0,0]*B)),h=h,l=l,k=k,
                    variance=v,bias=q[0],se=se(q),inner_overall=g[i,j,0,0],inner_se=se(g[i,j,0]),
                    threshold_stat=np.sqrt(max(0.,(h-k*k/l)/l))))
    save('verified',report)
if __name__=='__main__':
    for idx,tag in enumerate(CASES):validate(tag,idx)
    summarize()
