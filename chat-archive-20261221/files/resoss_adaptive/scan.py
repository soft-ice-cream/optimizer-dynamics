"""Independent scale diagnostics. Exact gradient vector per history; retain only block sufficient statistics."""
from common import *
BLOCK=512
B=64
def scan(tag,eps,stress,base):
    net.select('old')
    rows=[];ds=[];start=time.perf_counter()
    for b in range(B):
        seed=base+100*b
        p=levels.setup(BLOCK,seed,stress)
        h,l=paired(BLOCK,seed,eps,stress,individual=True)
        d=h-l;dh,dl,dg=inner(h,h),inner(l,l),inner(h,l)
        k=2*p['nonlinear'].astype(int)+p['shared'].astype(int)
        group=[]
        for g,ix in enumerate([np.ones(BLOCK,bool)]+[k==s for s in range(4)]):
            count=int(ix.sum())
            x=h[ix].mean(0);y=l[ix].mean(0)
            a=(dh[ix].sum()-count*(x@x))/(count-1)
            c=(dl[ix].sum()-count*(y@y))/(count-1)
            r=(dg[ix].sum()-count*(x@y))/(count-1)
            diff=x-y
            group.append(diff)
            rows.append(dict(case=tag,group=g,block=b,n=count,seed=seed,h=a,l=c,k=r,d=a+c-2*r,mean_norm=x@x))
        ds.append(group)
        if (b+1)%16==0:print('scan',tag,b+1,round(time.perf_counter()-start,2),flush=True)
    save('scan_'+tag,rows)
    ds=np.array(ds)
    np.savez_compressed(ROOT/('scan_'+tag+'.npz'),diff=ds)
def analysis():
    out=[]
    for tag in CASES:
        tb=table('scan_'+tag)
        diff=np.load(ROOT/('scan_'+tag+'.npz'))['diff']
        for i in range(diff.shape[1]):
            d=diff[:,i];b=u2(d)
            jack=np.array([u2(np.delete(d,j,axis=0)) for j in range(len(d))])
            h,l,k=np.mean([[float(r[q]) for q in ('h','l','k')] for r in tb if int(r['group'])==i],axis=0)
            out.append(dict(case=tag,group=i,h=h,l=l,k=k,residual=h+l-2*k,projected=h-k*k/l,
              norm2=b,jack_se=np.sqrt((len(d)-1)*np.var(jack)),replicates=len(d)))
    save('scan',out)
if __name__=='__main__':
    for i,(tag,(eps,stress)) in enumerate(CASES.items()):scan(tag,eps,stress,15300000+10000*i)
    analysis()
