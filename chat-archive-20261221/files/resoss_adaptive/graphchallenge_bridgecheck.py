"""Dense covariance, conditional simulation and privileged physical identities."""
from graphchallenge_bridge import *
import node_physics as phy
def check_draw(name,Y,mean,cov,mhat):
    sd=np.sqrt(np.diag(cov))
    n=len(Y)
    e=np.max(abs(mean-mhat))
    z=np.max(abs(Y.mean(0)-mean)/sd)
    c=np.max(abs(np.cov(Y.T)-cov)/(sd[:,None]*sd[None,:]))
    assert e<1.e-10 and z<.05 and c<.06,(name,e,z,c)
    return dict(model=name,n=n,deterministic=e,sample_mean_sd=z,sample_cov_sd=c)
def clock_check(seed=1887210000,n=20000):
    K=5;L=K*S
    gen=np.random.default_rng(seed)
    r=gen.uniform(.35,1.4,K-1);noise=gen.uniform(.02,.12,K);delta=gen.uniform(-.4,.4,K-1)
    D=.004;V=.09;trend=.003
    u=(np.arange(S)+.5)/S
    R=np.zeros((K-1,L))
    for j in range(K-1):
        R[j,j*S:(j+1)*S]=u
        R[j,(j+1)*S:(j+2)*S]=1.-u
    P0=np.eye(L)*(V/S)+trend/S**2
    R0=P0@R.T
    W=(2./3.)*np.eye(K-1)+(np.eye(K-1,k=1)+np.eye(K-1,k=-1))/6.
    A=np.diff(np.eye(K),axis=0)
    Q=R@R0+D*W/r[:,None]/r+(A*(noise**2+V/(12.*S*S)))@A.T
    inv=R0@np.linalg.inv(Q)
    mean=inv@delta;cov=P0-inv@R0.T
    def drawset(n,sample):
        def rep(a):return np.broadcast_to(a,(n,*np.shape(a)))
        return conditional_increments(rep(delta),rep(r),rep(noise),rep(D),rep(V),trend,gen,sample=sample).reshape(n,L)
    return check_draw('clock',drawset(n,True),mean,cov,drawset(1,False)[0])
def smooth_check(seed=1887220000,n=16000):
    K=5;L=K*S
    gen=np.random.default_rng(seed)
    a=gen.normal(size=L)*.05
    D=.004;G=.009;sigma=.08
    x=gen.normal(size=L//2)
    decay=np.exp(-2.*G/S);b=np.sqrt((D/G)*(1.-decay**2))
    P0=np.eye(2,L+2)
    H=np.empty((L,L+2))
    for j in range(L):
        theta=2.*np.pi/S+a[j]
        c=np.cos(theta);s=np.sin(theta)
        H[j]=P0[0]
        P0[1]*=decay
        P0[1,j+2]+=b
        P0=np.array([[c,s],[-s,c]])@P0
    B=H@H.T;R=B[:,::2]
    Q=B[::2,::2]+np.eye(L//2)*P*sigma**2
    inv=R@np.linalg.inv(Q)
    mean=inv@x;cov=B-inv@R.T
    def drawset(n,mode):
        def rep(v):return np.broadcast_to(v,(n,1,*np.shape(v)))
        d=dict(a=rep(a),D=rep(D),G=rep(G),sigma=rep(sigma))
        return source(rep(x.reshape(K,P)),d,mode,seed+10).reshape(n,L)
    return check_draw('smooth',drawset(n,'sample'),mean,cov,drawset(1,'smooth')[0])
def physical_check(seed=1887230000):
    worst=0.
    for regime in (False,True):
        for n in (2,5,10):
            B=16;s=seed+int(regime)*1000+10*n
            x=phy.parameters(B,n,s,DT,stress=regime)
            atoms=phy.randoms(x,s+1)
            y,q=phy.integrate(x,atoms)
            d=dict(a=atoms[1].transpose(1,2,0)-2.*np.pi/S,G=x['gamma']*DT)
            for lam in (-.06,0.,.06,1.):
                z=replay.simulate(B,n,12,s,stress=regime,strength=lam,paired=False)
                pred=apply_force(y,d,q,z['A'],lam)
                worst=max(worst,np.max(np.abs(pred-z['real'])))
    assert worst<1.e-11,worst
    return dict(model='physical',n=6*B,deterministic=worst,sample_mean_sd='',sample_cov_sd='')
if __name__=='__main__':
    rows=[clock_check(),smooth_check(),physical_check()]
    for a in rows:print(a)
    save('graphchallenge_bridgecheck',rows)
