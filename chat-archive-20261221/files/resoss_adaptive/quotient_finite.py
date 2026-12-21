"""Finite-clock regularization of the marginal-score control.

The score projection interpolates between full observation and total
phase uncertainty. It needs the clock only during simulator training.
"""
from quotient_variance import *
def speed(a,d,improved=False):
    z=a['last']+unstack(a['bias'])
    if improved:
        u,v=mean_factors(d)
        r=columns(u.reshape(1,d.K,S,d.m).sum(2))[0]
        t=columns((1j*v*u).reshape(1,d.K,S,d.m).sum(2))[0]
        z=z+unstack(a['D']@r)
        dx=stack(1j*d.freq*z)+a['D']@t
    else:
        dx=stack(1j*d.freq*z)
    return mv(a['W'],dx)*clock_std(d)
def finite(delta,h,w):
    """Stable at zero clock; h is the whitened derivative per standard normal."""
    den=1.+inner(h,h)
    u=h/den[:,None]
    B=np.eye(4)-outer(u,h)
    x,R=invert(delta)
    y=mv(B,x)
    V=B@R@B.transpose(0,2,1)
    V+=cross(y,u)*w[:,None,None]+outer(u,u)*(w*w-1.)[:,None,None]
    return vector(y+u*w[:,None],V)
def endpoint(phi,d):
    return phi/clock_std(d)if d.nu>0 else np.zeros_like(phi)
def make(a,q,k,d,improved=False):
    return finite(k['raw']-k[q],speed(a,d,improved),endpoint(k['angle'],d))
def observations(a,g,z,t,d,s):
    k=reduced(a,g,z,t,d,s)
    size=max(1024,int(np.ceil(128*d.nu*d.m/d.heat)))
    p=points(a,k['end'],d,size,8.,32)
    P=projection(p['tng'])
    w=p['score']
    out=dict(raw=w)
    for key in ('full','micro','microphase'):
        delta=k['raw']-k[key]
        out['plain_'+key]=w-delta
        out['project_'+key]=w-project(delta,P)
        out['finite_'+key]=w-make(a,key,k,d)
        out['curve_'+key]=w-make(a,key,k,d,True)
    h=speed(a,d,True)
    out['h']=np.sqrt(inner(h,h))
    return out
def designs(m):
    for K in (4,12):
        for nu in (0.,.01,.02,.05,.1,.2,.5,1.,1.5):
            yield Spec(m=m,K=K,nu=nu,tau=.48,heat=.25)
    for k in (8,16,32,64):
        for ratio in (.05,.20):
            heat=np.sqrt(2./k)
            yield Spec(m=m,K=k,nu=ratio*heat,tau=.48,heat=heat)
def play(d,s,count):
    z,t=conditions(count,s)
    prev=[]
    for i in range(0,count,128):
        r=z[i:i+128];q=t[i:i+128];g,a=input_data(r,q,d)
        val=[observations(a,g,r,q,d,s+50+2*i+j)for j in (0,1)]
        prev.append({k:np.stack([v[k]for v in val])for k in val[0]})
    v={k:np.concatenate([q[k]for q in prev],axis=1)for k in prev[0]}
    h=v.pop('h')[0]
    rows=[]
    def variance(v):return .5*inner(v[0]-v[1],v[0]-v[1])
    for k,b in v.items():
        val=variance(b);u=variance(v['raw'])
        m=(b-v['raw']).mean(0)
        ztest=abs(m.mean(0))/(m.std(0,ddof=1)/np.sqrt(count)+1.e-12)
        rows.append(dict(m=d.m,K=d.K,clock=d.nu,heat=d.heat,method=k,n=count,
            variance=val.mean(),sd=val.std(ddof=1)/np.sqrt(len(val)),relative=val.mean()/u.mean(),
            first=variance(b[:,:,:4]).mean(),second=variance(b[:,:,4:]).mean(),
            signal=inner(b[0],b[1]).mean(),maxz=ztest.max(),rho=np.median(h),q95=np.quantile(h,.95)))
    return rows
def run(m,count=2048):
    rows=[];start=time.perf_counter()
    for j,d in enumerate(designs(m)):
        s=3700000000+m*500000+10000*j
        r=play(d,s,count)
        rows.extend(r);save(f'quotient_finite_{m}',rows)
        print(m,d.K,round(d.nu,4),round(time.perf_counter()-start,1),'rho %.3g'%r[0]['rho'],
          *['%.3g'%v['variance']for v in r if v['method']=='raw'or v['method'].endswith('microphase')],flush=True)
def check():
    rows=[]
    for m in (2,3):
        for nu in (0.,.02,.1,1.):
            d=Spec(m=m,K=4,heat=.25,nu=nu)
            z,t=conditions(256,3709999900+m)
            e,c=draws(len(z),d,3709999910+m)
            g,a=input_data(z,t,d)
            q=physical(z,t,e,c,d)
            x,y,v,r=values(a,g,d,q,c)
            s=speed(a,d,True)
            w=endpoint(q['phi'][:,-1],d)
            P=np.linalg.inv(np.eye(4)+outer(s,s))
            h=mv(P,y+s*w[:,None])
            direct=vector(h,outer(h,h)-P)
            ours=finite(moments(y),s,w)
            err=abs(ours-direct).max()
            def center(x):
                z=a['last']+unstack(a['bias'])+unstack((a['D']@curves(d,np.array([x]))[0]))
                return mv(a['W'],stack(z*phasor(x*d.freq)))
            h0=1.e-6
            der=abs((center(h0)-center(-h0))/(2.*h0)*clock_std(d)-s).max()
            assert err<1.e-9 and der<1.e-6
            row=dict(m=m,nu=nu,control=err,derivative=der)
            rows.append(row);print(row)
    save('quotient_finite_check',rows)
if __name__=='__main__':
    if not sys.argv[1:]:check()
    else:run(*map(int,sys.argv[1:]))
