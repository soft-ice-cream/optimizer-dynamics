"""Exact conditional projections in a finite discrete frozen experiment.

The hidden grid is also used to draw data. The conditional projections are
exact for this finite experiment. They are not Bayes scores on the microsteps.
"""
from common import np,save,table,ci,time,sys
from scipy.special import softmax
from scipy.stats import rankdata
import mixture_limit as mix
from ends_audit_direct import LO,HI
from math import pi
METHODS=('scalar','split','radial_pair','tangent_pair','context')
DESIGN=[(m,c)for m in (1,2,3)for c in (1.e-6,.01,.1,1.)]

def experience(m,c,n,seed,thermal=3,clock=5,J=48,details=False):
    rng=np.random.default_rng(seed)
    grid,lw=mix.grid(thermal,clock)
    r=np.sqrt(rng.uniform(.45,1.85,(n,2)))
    sig=rng.uniform(LO,HI,(n,2))
    psi=rng.uniform(-np.pi,np.pi,n)
    q=2.**(-.5*(m+1))*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])
    R=np.column_stack([q*np.sin(psi[:,None])*np.array([-1.,1.]),q*np.cos(psi[:,None])])
    scale=r*np.array([[1.,m]])
    j=np.arange(1,J+1)
    a=1./(pi*j)**2
    w=c*a;d=-2.*np.sqrt(2.)*a*(j%2)
    node=grid[rng.choice(len(grid),size=n,p=np.exp(lw))]
    z=rng.normal(size=(n,J,4))
    v=np.sqrt(sig[:,None,:]**2+w[None,:,None]*node[:,None,:2])
    z[:,:,:2]*=v;z[:,:,2:]*=v
    t=rng.normal(size=(n,J,2))
    common=node[:,3]==1.
    t[common,:,1]=t[common,:,0]
    z[:,:,2:]+=t*scale[:,None,:]*np.sqrt(w[None,:,None]*node[:,None,2:3])
    tail=mix.evidence(z[:,1:],w[1:],d[1:],R,scale,sig**2,grid)
    lp=lw+tail[:,:,0]
    rest=tail[:,:,1]
    linear=mix.evidence(z,w,d,R,scale,sig**2,mix.grid(flag='linear')[0])[:,0,1]
    def quantities(grid):
        a=sig[:,0:1]**2+w[0]*grid[:,0]
        b=sig[:,1:2]**2+w[0]*grid[:,1]
        p=a+w[0]*scale[:,0:1]**2*grid[:,2]
        t=b+w[0]*scale[:,1:2]**2*grid[:,2]
        cross=w[0]*scale.prod(1)[:,None]*grid[:,2]*grid[:,3]
        det=p*t-cross**2
        co=(R[:,0:1]/a,R[:,1:2]/b,(t*R[:,2:3]-cross*R[:,3:4])/det,
            (p*R[:,3:4]-cross*R[:,2:3])/det)
        return a,b,p,t,cross,det,co
    a,b,p,t,u,det,co=quantities(grid)
    x,y,X,Y=[z[:,0,i,None]for i in range(4)]
    def full():
        lr=-.5*(np.log(a*b)+x*x/a+y*y/b)
        fr=d[0]*(co[0]*x+co[1]*y)
        lt=-.5*(np.log(det)+(t*X*X+p*Y*Y-2.*u*X*Y)/det)
        ft=d[0]*(co[2]*X+co[3]*Y)
        return lr,fr,lt,ft
    def lines(vec):
        v0,v1,v2,v3=vec
        sr=v0*x+v1*y;st=v2*X+v3*Y
        dr=v0*R[:,0:1]+v1*R[:,1:2];dt=v2*R[:,2:3]+v3*R[:,3:4]
        vr=v0*v0*a+v1*v1*b;vt=v2*v2*p+v3*v3*t+2.*u*v2*v3
        def stats(s,h,v):
            return -.5*(np.log(v)+s*s/v),d[0]*h*s/v
        return (*stats(sr,dr,vr),*stats(st,dt,vt),*stats(sr+st,dr+dt,vr+vt))
    def project(ell,h):
        return (softmax(lp+ell,axis=1)*(rest+h)).sum(1)
    coef=quantities(mix.grid(flag='linear')[0])[-1]
    prior=softmax(lp,axis=1)
    ctx=tuple((prior*z).sum(1,keepdims=True)for z in co)
    lr,fr,lt,ft=full()
    er,hr,et,ht,ef,hf=lines(coef)
    lc,hc=lines(ctx)[-2:]
    out=dict(full=project(lr+lt,fr+ft),linear=linear,scalar=project(ef,hf),
             split=project(er+et,hr+ht),radial_pair=project(lr+et,fr+ht),
             tangent_pair=project(er+lt,hr+ft),context=project(lc,hc))
    if details:
        return out,dict(z=z,R=R,a=a,b=b,p=p,t=t,u=u,d=d,lp=lp,rest=rest,
                        coef=np.column_stack(coef),ctx=np.column_stack(ctx))
    return out

def dense():
    records=[]
    for m,c in DESIGN:
        out,v=experience(m,c,3,2530040000+len(records),details=True)
        for i in range(3):
            e=v['coef'][i];context=v['ctx'][i]
            Z=v['z'][i,0];R=v['R'][i]
            V=np.zeros((v['a'].shape[1],4,4))
            for j,key in enumerate(['a','b','p','t']):V[:,j,j]=v[key][i]
            V[:,2,3]=V[:,3,2]=v['u'][i]
            U=np.eye(4)
            radial=e.copy();radial[2:]=0.
            angular=e.copy();angular[:2]=0.
            maps=dict(full=U,scalar=e[None],split=np.stack([radial,angular]),
                      radial_pair=np.vstack([U[:2],angular]),tangent_pair=np.vstack([radial,U[2:]]),
                      context=context[None])
            for k,A in maps.items():
                Q=A@V@A.T
                t=A@Z
                x=np.linalg.inv(Q)@t
                p=softmax(v['lp'][i]-.5*(np.linalg.slogdet(Q)[1]+x@t))
                f=v['rest'][i]+v['d'][0]*(x@(A@R))
                err=abs(p@f-out[k][i])
                assert err<1.e-10
                records.append(dict(m=m,c=c,i=i,key=k,error=err))
    save('ends_audit_projection_check',records)
    print('dense',max(x['error']for x in records))

def block(i,u,parts=4,size=512):
    m,c=DESIGN[i]
    seed=2530100000+100000*i+100*u
    parts=[experience(m,c,size,seed+j)for j in range(parts)]
    out={k:np.concatenate([r[k]for r in parts])for k in parts[0]}
    f=out['full'];g=out['linear'];n=len(f)
    rank=lambda x:(2.*rankdata(x)-n-1.)/(n-1)
    A=rank(f);s=np.sign(f)
    sq=lambda x:np.mean(x*x)
    base=dict(i=i,m=m,c=c,u=u,n=n,seed=seed,F=sq(f),gain=sq(f-g),
              acc=np.mean(abs(f)),auc=np.mean(A*f))
    rows=[]
    for name in ('linear',*METHODS):
        z=out[name]
        rows.append(dict(**base,method=name,squared=sq(f-z),acc_loss=np.mean((s-np.sign(z))*f),
               auc_loss=np.mean((A-rank(z))*f),orthogonal=np.mean(z*(f-z))))
    return rows

def run():
    rows=[]
    for i in range(len(DESIGN)):
        t=time.perf_counter()
        batches=sum([block(i,u)for u in range(24)],[])
        rows.extend(batches)
        save('ends_audit_projection_run',rows)
        print(i,*DESIGN[i],round(time.perf_counter()-t,1),
           *[round(sum(x['squared']for x in batches if x['method']==key)/
                   sum(x['gain']for x in batches if x['method']==key),4)
             for key in METHODS],flush=True)

def report():
    data=table('ends_audit_projection_run')
    rows=[]
    for i,(m,c)in enumerate(DESIGN):
        for method in ('linear',*METHODS):
            group=[q for q in data if int(q['i'])==i and q['method']==method]
            assert len(group)==24 and len({x['seed']for x in group})==24
            get=lambda k:np.array([float(x[k]) for x in group])
            for num,den in [('squared','gain'),('squared','F'),('acc_loss','acc'),
                     ('auc_loss','auc'),('gain','F'),('orthogonal','F')]:
                a=get(num);b=get(den);r=a.mean()/b.mean()
                mid,lo,hi=ci(r+(a-r*b)/b.mean())
                rows.append(dict(i=i,m=m,c=c,method=method,num=num,den=den,
                                 ratio=mid,lo=lo,hi=hi,mean=a.mean()))
    save('ends_audit_projection_summary',rows)
if __name__=='__main__':{'dense':dense,'run':run,'report':report}[sys.argv[1]]()
