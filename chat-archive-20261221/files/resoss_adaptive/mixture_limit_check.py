"""Independent dense checks of the continuous proposal, score and balance."""
from common import *
from period_core import draws,S,quadrature
from period_bounded import simulate
import mixture_limit as mode
import mixture_limit_mh as mh
import mixture_limit_block as blk
from weak_posterior import observable
from scipy.special import expit

def plain(x):return np.stack([x.real,x.imag],axis=-1).ravel()
def recover(u,K,shared):
    w=u[:2*K*S].reshape(K,2,S)
    c=u[2*K*S:].reshape(K,1 if shared else 2,S)
    if shared:c=np.repeat(c,2,axis=1)
    return w,c

def dense(periods,m,tau,x,row,terminal):
    # Differentiate the nominal q,p rotation directly, one column per
    # physical microstep innovation, without the closed-form interval maps.
    n=periods*S
    both=row[-1]>.5
    d=(3 if both else 4)*n
    mat=np.zeros((periods,2,d),complex)
    w=2*np.pi*np.array([1.,m])/S
    y=np.zeros((2,d));v=y.copy()
    for k in range(periods):
        for j in range(S):
            if j%2==0:
                c=np.exp(-1j*j*w)*np.sqrt(2.)/(S//2)
                mat[k]+=c[:,None]*y
            for ell in (0,1):
                a=(2*k+ell)*S+j
                b=2*n+((1 if both else 2)*k+(0 if both else ell))*S+j
                v[ell,a]+=2.*np.sqrt(row[ell]*row[ell+2]*tau/(n))
                angle=w[ell];c=np.cos(angle);s=np.sin(angle)
                y[ell],v[ell]=c*y[ell]+s*v[ell],c*v[ell]-s*y[ell]
                point=x[ell]*np.exp(1j*angle*(j+1))
                direction=1j*point*row[5]*(1 if ell==0 else m)*np.sqrt(tau/n)
                y[ell,b]+=np.sqrt(2.)*direction.real
                v[ell,b]-=np.sqrt(2.)*direction.imag
        if terminal:mat[k]=(y-1j*v)/np.sqrt(2.)
    return np.stack([mat.real,mat.imag],axis=2).reshape(4*periods,d)

def check_one(m,K,tau,shared,terminal,seed):
    n=1
    data=draws(n,K,m,seed,clock='shared' if shared else 'independent')
    rng=np.random.default_rng(seed+10)
    th=rng.uniform(-.8,.8,n)
    y=simulate(data,m,th,tau)[0]
    sig=data[6]
    proposal=mh.proposal if terminal else blk.proposal
    s=proposal(data,y,m,th,seed+20,tau,pool=8,details=True)
    x=s['x'];a=s['candidates']
    X=plain(x[0]);R=plain(mode.averaged(x,m)[0]);eps=tau/K
    V=np.tile(np.repeat(sig[0],2),K)
    v=plain(y[0])
    D=np.kron(np.diff(np.eye(K),axis=0),np.eye(4))
    Kmap=blk.geometry(x,m)
    xtrue=(data[0]-1j*data[1])/np.sqrt(2.)
    ids=[0,int(s['idx'][0]),4]
    def compare(rowid):
        row=a[0,rowid];both=bool(row[-1])
        M=dense(K,m,tau,x[0],row,terminal)
        W=D@M
        C=W@W.T+(D*V**2)@D.T
        count=M.shape[1]
        u=rng.normal(size=count)
        e,clk=recover(u,K,both)
        e=e[None];clk=clk[None]
        err=rng.normal(size=len(v))
        noise=(err[0::2]+1j*err[1::2]).reshape(1,K,2)
        clock=row[5]*np.array([1.,m])
        vel=x[0]*(-row[2:4]-.5*clock**2+1j*np.array([0.,row[4]]))
        H=eps*(plain(vel)+th[0]*R)
        mean=np.kron(np.arange(K)+.5,H)*(0. if terminal else 1.)
        z0=rng.normal(size=(1,2))+1j*rng.normal(size=(1,2))
        if terminal:
            xp,ep,cp,path=mh.correct(y,m,tau,sig,row[None],e,clk,noise,z0,x)
            Q=mh.projected(e,clk,m,tau,x,row[None])
        else:
            diag,sub=blk.moments(Kmap,s['nodes'][:,[rowid]],sig,eps,m)
            drift,dir0=blk.drift(x,a[:,[rowid]],m,th,eps)
            xp,ep,cp,path=blk.correct(y,m,tau,sig,row[None],e,clk,noise,z0,Kmap,drift[:,0],diag,sub)
            Q=blk.path(e,clk,Kmap,row[None],drift[:,0],m,eps)
        rr=D@(v-mean)
        delta=np.linalg.solve(C,rr)
        Z=eps*np.tile(R,K-1)
        mu=np.linalg.solve(C,Z)
        ld=-.5*(np.linalg.slogdet(C)[1]+rr@delta)
        if terminal:ld+=2.*np.log(K)
        check=[ld,Z@delta,Z@mu]
        value=s['values'][0,rowid]*np.array([1.,np.sqrt(K)*tau if terminal else 1.,K*tau*tau if terminal else 1.])
        assert np.linalg.slogdet(C)[0]==1.
        uprime=u+W.T@np.linalg.solve(C,D@(v-mean-M@u-V*err))
        ucode=np.r_[ep.ravel(),cp[:,:,:1 if both else 2].ravel()]
        mpost=(v-mean-M@uprime).reshape(K,4).mean(0)+np.repeat(sig[0],2)*plain(z0[0])/np.sqrt(K)
        out=dict(value=abs(check-value).max(),sample=abs(uprime-ucode).max(),projection=abs(plain(Q[0])-mean-M@u).max(),
            intercept=max(abs(plain(xp[0])-mpost)),post=abs(plain(path[0])-mean-M@uprime).max())
        if not terminal:
            explicit=np.kron(np.eye(K-1),diag[0,0])+np.kron(np.eye(K-1,k=-1),sub[0,0])+np.kron(np.eye(K-1,k=1),sub[0,0].T)
            out['matrix']=abs(explicit-C).max()
        else:out['matrix']=0.
        return out
    results=[compare(idx)for idx in ids]
    selected=a[0,int(s['idx'][0])]
    Dnew=(np.sqrt(2.)*s['xp'].real,-np.sqrt(2.)*s['xp'].imag,
          selected[None,:2],selected[None,2:4],np.array([[0.,selected[4]]]),
          selected[5]*np.array([[1.,m]]),sig,s['proposed_xi'],s['proposed_clock'],np.zeros_like(data[9]))
    yp=simulate(Dnew,m,th,tau)[0]
    err=max(abs(yp.ravel()-s['yp'].ravel()))
    old=(y-xtrue[:,None,:]-s['projected_current'])/sig[:,None,:]
    new=(y-s['xp'][:,None,:]-s['projected_proposed'])/sig[:,None,:]
    logold=.5*(np.linalg.norm(old)**2-np.linalg.norm(data[9])**2)
    lognew=.5*(np.linalg.norm(new)**2-np.linalg.norm((yp-y)/sig[:,None,:])**2)
    err=max(err,abs(logold-s['current_log_ratio'][0]),abs(lognew-s['proposed_log_ratio'][0]))
    baseline=max(abs(mode.predict(y,m,tau,flag='linear')-observable(y,m,tau)))
    stats=dict(m=m,K=K,c=K*tau,shared=shared,terminal=int(terminal),seed=seed)
    stats.update({k:max(q[k]for q in results)for k in results[0]})
    stats.update(ratio=err,baseline=baseline)
    assert max(list(stats.values())[6:])<2.e-7,stats
    return stats

def categorical():
    # Arbitrary target mass with candidate-only states, exact summation.
    rows=[]
    for i in range(36):
        rng=np.random.default_rng(1970030000+i)
        p=rng.random(8);p[-(i%3+1):]=0.;p/=p.sum()
        q=rng.random(8);q/=q.sum()
        H=rng.normal(size=8)
        ratio=p/q
        D=H[None,:]-H[:,None]
        joint=p[:,None]*q
        b=ratio[None,:]/np.maximum(1.e-300,ratio[:,None]+ratio[None,:])
        gain=joint*D*b
        barker=b*D
        beta=rng.random()
        delta=barker+beta*(barker+q@H-H[None,:])
        identity=(delta*joint).sum()
        var_reduction=(joint*(H[:,None]**2-(H[:,None]+barker)**2)).sum()
        reduction=(joint*b*(1.-b)*D*D).sum()
        vals=dict(case=i,balance=abs(gain+gain.T).max(),center=abs(identity),var=abs(var_reduction-reduction))
        assert max(list(vals.values())[1:])<1.e-12
        rows.append(vals)
    save('mixture_limit_categorical',rows)

def thermal_check():
    rows=[]
    for k in range(1,8):
        x,p=mode.thermal_nodes(k)
        for j in range(2*k):
            raw=lambda a,b:((b**(j+1)-a**(j+1))/(j+1))/(b-a)
            h=raw(.18,.75)*raw(.055,.22)
            error=abs(p@(x**j)/h-1.)
            assert error<1.e-11
            rows.append(dict(k=k,j=j,error=error))
    save('mixture_limit_quadrature',rows)

def run():
    categorical();thermal_check()
    rows=[]
    for m in (1,2,3):
        for K,c in ((2,.0003),(4,.1),(7,.36),(12,8.64)):
            for shared in (0,1):
                for endpoint in (0,1):
                    seed=1970040000+100*len(rows)
                    row=check_one(m,K,c/K,shared,endpoint,seed)
                    rows.append(row);print(m,K,shared,endpoint,max(list(row.values())[6:]),flush=True)
    save('mixture_limit_check',rows)
    print({k:max(v[k]for v in rows)for k in list(rows[0])[6:]},flush=True)
if __name__=='__main__':run()
