"""Independent reduction of the optimal white-noise single-record label.

Only disjoint intervals and the desired unit overlap carry current.
The remaining linear system uses fewer unknowns than the record length.
"""
from rotorx_core import *
from functools import lru_cache

@lru_cache(None)
def reduced(m,h=H,mode='arbitrary',order=1):
    n=order;d=2*(m-n);M=h-d;b=2*n;s=b-1
    if not 1<=n<m or mode not in ('arbitrary','point','window'):
        raise ValueError((m,mode,order))
    gap=int(mode!='point')
    if h<2*(m+n)+1+gap:raise ValueError('need a disjoint control')
    j=np.arange(1,M)
    t=np.arange(M)
    count=np.where(t==0,d+1,2)-(t==b)
    u=j[:,None]
    per=2.*np.maximum(M-u-t,0.)*(u>=t+gap)
    sink=per[:,b]
    C=per*count
    keep=np.flatnonzero(C.sum(0)>0.)
    C=C[:,keep]
    trans=C.T/C.sum(0)[:,None]
    L=np.diag(C.sum(1)+sink)-C@trans
    source=np.zeros(len(L));source[s-1]=1.
    phi=np.linalg.solve(L,source)
    pc=np.zeros(len(t))
    pc[keep]=trans@phi
    first=.5/(M-s-b)
    R=first+phi[s-1]
    peak=1./C[s-1].sum()
    # A feasible certificate. Divide at j=s in proportion to first-edge
    # conductances. Use each of the remaining admissible j as a path
    # to the target lag. Inverse resistances choose their loads.
    a=C[s-1]/C[s-1].sum()
    good=sink>0.
    resistance=1./sink[good]+np.sum(a[a>0.]**2/C[good][:,a>0.],axis=1)
    upper=first+peak+1./np.sum(1./resistance)
    lower=first+peak
    if not lower-1.e-10<=R<=upper+1.e-10:raise ArithmeticError((lower,R,upper))
    return dict(phi=np.r_[0.,phi],pc=pc,resistance=R,source=first,lower=lower,upper=upper,
                asymptotic=.5*(1.+1./(2*(m+n)-1-2*gap)))
def slots(m,h=H,mode='arbitrary',order=1):
    r=reduced(m,h,mode,order)
    b=2*order;d=2*(m-order);M=h-d
    gap=int(mode!='point')
    out={}
    for j in range(1,M):
        # The sole source has a unit overlap.
        labels=range(-j-d+gap,j-gap+1)
        if j==b-1:labels=(*labels,b)
        for k in labels:
            l=k+d
            t=max(k,-l,0)
            size=M-j-t
            if size<=0:continue
            current=(r['source']if j==b-1 and k==b else
                     (0. if k==b else r['pc'][t])-r['phi'][j])
            for shift in (-j,d+j):
                first=max(0,-l,-shift,-shift-k)
                last=h-max(0,l,shift,shift+k)
                if last-first!=size:raise ArithmeticError('support')
                out[l,k,shift]=current
    return out
def validate():
    from rotorx_resistance import network
    rows=[]
    for m,n in ((2,1),(3,1),(4,1),(3,2),(4,3)):
        for h in sorted({2*(m+n)+1,2*(m+n)+2,max(2*(m+n)+2,12),18}):
            for mode in ('point','arbitrary','window'):
                if mode!='point'and h==2*(m+n)+1:continue
                r=reduced(m,h,mode,n)
                z=network(m,h,mode,n)
                f=slots(m,h,mode,n)
                w=np.array([f.get((l,k,j-i),0.)for l,k,i,j in z['cells']])
                active=abs(w)>1.e-10
                err=max(abs(w-z['w']).max(),abs(z['A']@w-z['f']).max(),
                     abs(z['resistance']-r['resistance']))
                rows.append(dict(m=m,order=n,H=h,mode=mode,R=r['resistance'],lower=r['lower'],upper=r['upper'],
                     entries=len(w),active=active.sum(),classes=len(f),error=err))
                if err>1.e-9:raise ArithmeticError(rows[-1])
                network.cache_clear()
    print('reduced',len(rows),'max error',max(v['error']for v in rows),flush=True)
    write('resistance_reduced',rows)
    rows=[]
    for m,n in ((2,1),(3,1),(4,1),(3,2),(4,3)):
        for h in (16,32,64,128,256,512):
            for mode in ('point','arbitrary'):
                r=reduced(m,h,mode,n)
                rows.append(dict(m=m,order=n,H=h,mode=mode,R=r['resistance'],lower=r['lower'],upper=r['upper'],
                      finite=h*r['resistance'],limit=r['asymptotic'],error=h*r['resistance']-r['asymptotic']))
    write('resistance_asymptotic',rows)
if __name__=='__main__':validate()
