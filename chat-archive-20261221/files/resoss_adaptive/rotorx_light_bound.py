"""Check single- and multiple-record bounds without raw data or SciPy."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'

def read(stem):
    with (ROOT/f'rotorx_{stem}.csv').open(encoding='utf-8-sig')as stream:
        return list(csv.DictReader(stream))
def require(test,*detail):
    if not test:raise ArithmeticError(detail)
def estimate(m,n,h,delta):
    # Independent nodal solve without the Schur complement in the main code.
    diff=2*(m-n)
    sink=2*n
    edges=[]
    for j in range(1,h-diff):
        for t in range(j+1-delta):
            size=2*(h-diff-j-t)
            if size<=0:continue
            count=(diff+1 if t==0 else 2)-int(t==sink)
            edges.append((('distance',j),('control',t),size*count))
            if t==sink:edges.append((('distance',j),('sink',),size))
    edges.append((('source',),('distance',sink-1),2*(h-2*m-2*n+1)))
    names=sorted(set(q for a,b,_ in edges for q in (a,b)))
    names.remove(('sink',))
    slot={k:i for i,k in enumerate(names)}
    L=np.zeros((len(names),len(names)))
    for a,b,g in edges:
        i=slot[a]
        L[i,i]+=g
        if b in slot:
            j=slot[b]
            L[i,j]-=g;L[j,i]-=g;L[j,j]+=g
    y=np.zeros(len(names));y[slot['source',]]=1.
    return np.linalg.solve(L,y)@y
def verify_bounds():
    rows=read('resistance_bounds')
    errors=[]
    for a in rows:
        m,h=int(a['m']),int(a['H'])
        R=estimate(m,1,h,int(a['mode']!='point'))
        errors.extend([abs(R-float(a['r'])),abs(.5*R-float(a['lower_unit']))])
    for a in read('resistance_reduced'):
        m,n,h=int(a['m']),int(a['order']),int(a['H'])
        R=estimate(m,n,h,int(a['mode']!='point'))
        errors.append(abs(R-float(a['R'])))
        require(float(a['lower'])-1.e-10<=R<=float(a['upper'])+1.e-10,'bracket',a)
    flow=read('resistance_flow')
    for a in rows:
        if a['H']!='12':continue
        values=[r for r in flow if r['m']==a['m']and r['mode']==a['mode']]
        m=int(a['m'])
        cost=0.
        groups=defaultdict(float);lags=defaultdict(float)
        for r in values:
            l,k,d=int(r['l']),int(r['k']),int(r['delay'])
            i=np.arange(12)
            count=np.sum((i+l>=0)&(i+l<12)&(i+d>=0)&(i+d<12)&(i+d+k>=0)&(i+d+k<12))
            require(count==int(r['positions'])and l-k==2*m-2,'support')
            w=float(r['individual']);total=float(r['total'])
            errors.append(abs(w*count-total))
            left,right=sorted((0,l));start,stop=sorted((d,d+k))
            overlap=max(0,min(right,stop)-max(left,start))*int(np.sign(l*k))
            if a['mode']!='point':require(not {0,l}&{d,d+k},'endpoint')
            groups[k,overlap]+=total
            lags[d]+=total;cost+=count*w*w
        groups[2,1]-=1.;groups[2,0]+=1.
        errors.extend([max(map(abs,groups.values())),max(map(abs,lags.values())),abs(cost-float(a['r']))])
    require(max(errors)<1.e-9,'reference',max(errors))
    print('independent nodal and coefficient checks',len(errors),'maximum error',max(errors))
def verify_support():
    rows=read('improper_bounds')
    for z in rows:
        n,m=int(z['order']),int(z['m'])
        cutoff=2*(n+m)-3-int(z['mode']!='point')
        require((z['ok']=='True')==(int(z['memory'])<=cutoff),'cutoff',z)
        if z['ok']=='True':require(float(z['relative'])>=1.-1.e-7,'lower bound',z)
    cases=read('improper_certificates')
    for z in cases:
        n,m=int(z['order']),int(z['m'])
        d=int(z['mode']!='point')
        T=2*(m+n)-2
        M=T-d
        require(int(z['maximum'])==M-1 and int(z['largest_lag'])==M,'certificate',z)
        require(int(z['H'])==T+3+d and int(z['integer_gap'])==1,'minimum length',z)
        K=np.zeros((2*M+1,2*M+1))
        for sign in (-1,1):
            K[M+sign*M,M+sign*d]-=.25
            K[M+sign*d,M+sign*M]-=.25
        I=abs(np.arange(-M,M+1))
        J=(I[:,None]+I[None,:]==T)&(np.maximum.outer(I,I)==M)
        lower=1./np.linalg.svd(J.astype(float),compute_uv=False).sum()
        require(np.isclose(np.sum(K*J),-1.)and abs(lower-np.linalg.norm(K,ord=2))<1.e-11,'bias')
    print('memory and first excluded lag checks',len(rows),len(cases))
def verify_population():
    rows=read('improper_population')
    err=0.
    for r in rows:
        m=int(r['m'])
        signal=np.exp(-.035*m-.09)*np.expm1(float(r['c']))
        theory=signal+float(r['bias'])
        z=(float(r['observed'])-theory)/float(r['se'])
        err=max(err,abs(signal-float(r['target'])),abs(theory-float(r['expected'])),abs(z-float(r['z'])))
    require(err<1.e-9,'population',err)
    print('stationary Gaussian mean checks',len(rows),'maximum error',err)
def verify_shell():
    rows=read('improper_shell')
    err=0.
    for r in rows:
        T=2*(int(r['order'])+int(r['m']))-2
        delta=int(r['mode']!='point')
        M=T-delta;L=int(r['legal'])
        require(M==int(r['stress'])and -1<=L<M,'shell limits')
        idx=abs(np.arange(-M,M+1))
        F=((idx[:,None]+idx[None,:]==T)&(np.maximum.outer(idx,idx)>L))
        norm=np.linalg.svd(F.astype(float),compute_uv=False).sum()
        R=np.zeros_like(F,dtype=float)
        for q in range(delta,M+1):
            if max(q,T-q)<=L:continue
            w=np.sqrt((1.+(q>0))*(1.+(T-q>0)))/norm
            for sign in (-1,1):
                R[M+q*sign,M+(T-q)*sign]-=.5*w
        worst=np.linalg.norm(R,ord=2)
        require(np.max(abs(R-R.T))<1.e-12,'sign pairing')
        err=max(err,abs(norm-float(r['nuclear'])),abs(worst-float(r['actual'])),
                abs(1./norm-float(r['lower'])),abs(worst-1./norm))
    checks=read('improper_minimax')
    by=defaultdict(dict)
    for r in checks:
        group=tuple(r[k]for k in ('order','m','H','mode'))
        by[group][r['key']]=float(r['R'])
        lower=1./np.sqrt(8.) if r['mode']=='point'else .25
        require(float(r['actual'])>=lower-1.e-10,'minimum bias')
        err=max(err,abs(float(r['pairing'])+1),float(r['previous']),float(r['linear']))
        if r['key']!='robust':err=max(err,abs(float(r['actual'])-lower))
        if r['key']=='minimax':
            err=max(err,abs(float(r['R'])-float(r['minimum_R'])))
    for key,z in by.items():
        require(z['robust']<=z['minimax']+1.e-10<=z['explicit']+2.e-10,'variance order',key)
    require(err<1.e-8 and len(by)==10 and len(rows)==81,'bias comparison',err)
    print('quadratic bias checks',len(by),len(rows),'maximum error',err)
def enumerate_cells(h,n,m,mode):
    # Independently enumerate every pair of time intervals, without merging
    # translations. Keep one representative of each joint conjugate pair.
    i,r,j,s=np.indices((h,)*4).reshape(4,-1)
    L=r-i;K=s-j
    keep=(L>K)|((L==K)&(L>=0))
    if mode=='window':keep&=(i!=j)&(i!=s)&(r!=j)&(r!=s)
    i,r,j,s=(x[keep]for x in (i,r,j,s))
    L=r-i;K=s-j
    a=np.maximum(np.minimum(i,r),np.minimum(j,s))
    b=np.minimum(np.maximum(i,r),np.maximum(j,s))
    overlap=np.maximum(0,b-a)*np.sign(L*K)
    if mode=='window':
        inner=((L==0)&(np.minimum(j,s)<i)&(i<np.maximum(j,s)))|((K==0)&(np.minimum(i,r)<j)&(j<np.maximum(i,r)))
        overlap[inner]=-1
    endpoints=1*(r==j)+2*(r==s)+4*(i==j)+8*(i==s)
    opposite=8*(r==j)+4*(r==s)+2*(i==j)+1*(i==s)
    tag=np.where(L*n==K*m,np.minimum(endpoints,opposite),endpoints)
    if mode=='point':tag[:]=0
    classes=np.column_stack((L,K,overlap,tag))
    labels,idx=np.unique(classes,axis=0,return_inverse=True)
    idx=idx.ravel()
    source=(labels[:,0]==2*m)&(labels[:,1]==2*n)&(labels[:,3]==0)
    t=labels[:,2]
    target=source*((t==1).astype(int)-(t==0).astype(int))
    require((target**2).sum()==2,'missing physical target')
    M=2*(m+n)-2
    def check(v,result):
        c=np.bincount(idx,weights=v)/np.bincount(idx)
        require(np.all(v==c[idx])and c@target==result,'obstruction',n,m,h,mode)
    c1,c2=r-s,i-j
    p1,p2=r-j,i-s
    proper=(abs(c1)+abs(c2)==M)
    pseudo=(abs(p1)+abs(p2)==M)
    check(proper.astype(int)-pseudo*((mode=='point')|(p1*p2!=0)),1)
    if mode!='point':check((proper&(c1*c2<0)).astype(int)-(pseudo&(p1*p2<0)),0)
    df=np.where((L==0)&(K==0),.5,1.)
    def couples(x,y):
        code=(np.minimum(x,y)+h-1)*(2*h-1)+np.maximum(x,y)+h-1
        counts=(h-abs(x))*(h-abs(y))/(1.+(x==y))
        # The complete point and arbitrary layouts exhaust each lag pair.
        if mode!='window':require(np.all(np.bincount(code,weights=df)[code]==counts),'pair size')
        def apply(z):return np.bincount(code,weights=z)[code]/counts
        return apply
    proper,pseudo=couples(c1,c2),couples(p1,p2)
    root=np.sqrt(df)
    denom=np.bincount(idx,weights=df)
    w0=root*(target/denom)[idx]
    def null(z):return z-root*(np.bincount(idx,weights=z*root)/denom)[idx]
    def noise(z):return root*(proper(root*z)+pseudo(root*z))
    return w0,null,noise
def block_cost(w0,null,noise,g):
    # Direct projected conjugate gradients in the original time coordinates,
    # independently of the low-dimensional dual matrices in rotorx_block.py.
    def mat(z):return z+null(noise(z))/(g-1.)
    x=np.zeros_like(w0)
    r=-null(noise(w0))/(g-1.)
    d=r.copy()
    for step in range(80):
        norm=r@r
        if norm<1.e-25:break
        u=mat(d)
        alpha=norm/(d@u)
        x+=alpha*d
        r-=alpha*u
        d=r+(r@r/norm)*d
    w=w0+x
    gap=np.linalg.norm(null(w+noise(w)/(g-1.)))
    require(gap<1.e-10 and np.max(abs(x-null(x)))<1.e-10,'stationarity',g,gap)
    return w@(w+noise(w)/(g-1.))
def verify_block():
    rows=read('block_bound')
    tables=defaultdict(list)
    err=0.
    for r in rows:
        tables[int(r['H']),int(r['order']),int(r['m']),r['mode']].append(r)
    unit={}
    for (h,n,m,mode),group in tables.items():
        values=enumerate_cells(h,n,m,mode)
        w=values[0]
        b=2*(m+n)
        z=h-b-int(mode!='point')
        r0=1./(2*(h-b+1))+1./(z*(z+1))
        err=max(err,abs(r0-w@w))
        for r in group:
            g=int(r['g'])
            rg=block_cost(*values,g)
            err=max(err,abs(float(r['group'])-rg),abs(float(r['centered'])-r0),
                    abs(float(r['individual'])-r0-(rg-r0)/g),abs(rg/r0-float(r['ratio'])))
            unit[h,n,m,mode,g]=(r0,rg)
    for r in read('block_null'):
        g=int(r['g'])
        r0,rg=unit[12,1,int(r['m']),'arbitrary',g]
        bound={'mean':rg/g,'individual':r0+(rg-r0)/g,'difference':2*r0}[r['label']]
        bound*=.5*(.7*1.2)**2
        z=(float(r['observed'])-bound)/float(r['se'])
        err=max(err,abs(float(r['reference'])-bound),abs(z-float(r['z'])))
    population=read('block_population')
    shared={(r['m'],r['mode']):float(r['observed'])for r in population if r['key']=='shared'}
    for r in population:
        u=float(r['observed'])
        diff=u-float(r['target'])-float(r['coefficient'])*float(r['mean_weight'])
        err=max(err,abs(diff-float(r['difference'])),abs(diff/float(r['se'])-float(r['z'])),
                abs(u-shared[r['m'],r['mode']]-float(r['paired'])),float(r['gram']))
    require(len(tables)==15 and len(rows)==135 and err<1.e-8,'block',err)
    print('uncompressed block variance checks',len(rows),'maximum error',err)
if __name__=='__main__':
    verify_bounds()
    verify_support()
    verify_population()
    verify_shell()
    verify_block()
