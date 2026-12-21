"""End-to-end from scratch. Single-thread weighted vector-Jacobian products for every method."""
from policies import *
from dataclasses import asdict
from collections import deque
T=320
CSTEP=512
LIMIT=12.
TRAINREPS=12
ARMS=('avg','band','d3','band3','step','raw','full','shrink','focus')
LEARN=ROOT/'fit'
def folders():LEARN.mkdir(exist_ok=True)
def start_weights(i):
    rng=np.random.default_rng(21020101+101*i)
    for k,v in net.W.items():
        b=(35 if k.startswith('head.body.0') else 32)**-.5
        v[:]=rng.uniform(-b,b,v.shape)
def clone():
    return {k:v.copy() for k,v in net.W.items()}
def weighted(data,weights):
    if len(data)==1:return net.gradient(data[0])
    sizes=[len(x[0]) for x in data]
    past,m=[np.concatenate(a,axis=0) for a in zip(*data)]
    w=np.repeat(len(past)*np.array(weights)/np.array(sizes),sizes)[:,None]
    d,g,rot,tape=net.model(past)
    return net.mean_grad(d,g,tape,m*rot*w[:,:,None],scale=w)
def proposal(mode,j):
    a,d,ds,c=tariff()
    N=T*CSTEP
    C=budget(N)
    K=0;charge=0.
    if mode in ('step','raw'):
        h=c if mode=='step' else read('raw_cost')['price']
        pp=Plan(int(C/h),0,0.,0.,0.)
    elif mode=='full':
        pp=optimal(frozen('std'),C,a,d,True)
    elif mode in ('shrink','focus'):
        sector=3 if mode=='focus' else 0
        K=npilot(N,sector)
        assert K>=MIN_P
        charge=K*cost_pilot(sector)
        ha=[];la=[];ind=[]
        for b in range(K):
            seed=22000000+10000*j+300000*int(sector==3)+100*b
            h,l=get_mean(M,seed,'std',sector=sector or None,paired=True)
            ha.append(h);la.append(l)
            if sector:ind.append(get_mean(M,seed+10,'std'))
        x=estimate(np.array(ha),np.array(la),M)
        if sector:
            ell=M*np.var(ind,axis=0,ddof=1).sum()
            pp=targeted(ell,x.h+x.l-2*x.k,P**2*x.B,C-charge,a,ds)
        else:pp=optimal(x,C-charge,a,d)
    else:pp=Plan(int(C/price(mode)+1.e-8),0,0.,0.,0.)
    return pp,K,charge
def chunk(n,seed,mode,paired=False):
    if mode in ('step','raw'):
        dat=levels.sample(n,seed,False,mode,None,.06)
    else:
        dat=arrays(n,seed,'std','avg' if mode in ('full','focus','shrink') else mode,3 if paired and mode=='focus' else None,paired)
    return dat if paired else (dat,)
class Pool:
    def __init__(self,mode,rep,paired):
        self.draws=0
        self.base=25000000+200000*rep+100000*int(paired)
        self.buf=deque()
        self.mode=mode
        self.paired=paired
        self.offset=0
    def take(self,n):
        assert n>0
        parts=[]
        while n>0:
            if not self.buf:
                assert self.draws<1000
                self.buf.append(chunk(512,self.base+100*self.draws,self.mode,self.paired))
                self.draws+=1
            k=min(n,512-self.offset)
            sl=slice(self.offset,self.offset+k)
            parts.append([(x[sl],y[sl]) for x,y in self.buf[0]])
            self.offset+=k
            n-=k
            if self.offset==512:
                self.buf.popleft();self.offset=0
        if len(parts)==1:return parts[0]
        return [(np.concatenate([x for x,y in block]),np.concatenate([y for x,y in block])) for block in zip(*parts)]
def amounts(p,t):
    def cnt(x):return ((t+1)*x)//T-(t*x)//T
    n=cnt(p.n);m=cnt(p.m)
    # All steps with non-zero shrinkage must have at least one pair.
    if p.m and p.m<T: return CSTEP if p.n<1 else n,0
    return n,m
def gradient_step(p,mode,t,cheap,both):
    n,m=amounts(p,t)
    data=cheap.take(n)
    if not m:return weighted(data,[1.])
    data=both.take(m)+data
    r=p.lam
    if mode=='focus':w=[r*P,-r*P,1.]
    else:
        c=n/(m+n)*(1.-r+r*p.beta)
        w=[r,1.-r-c,c]
    assert abs(sum(w)-1.)<1.e-12
    return weighted(data,w)
def update(t,j,states):
    g=net.pack(j/max(1.,np.linalg.norm(j)))
    lr=.004*(.04+.48*(1+np.cos(np.pi*min(t,T)/T)))
    first,second=states
    for key,v in net.W.items():
        first[key]=.9*first[key]+.1*g[key]
        second[key]=.999*second[key]+.001*g[key]**2
        v*=1-.01*lr
        v-=lr*first[key]/(1-.9**(t+1))/(np.sqrt(second[key]/(1-.999**(t+1)))+1.e-8)
    assert all(np.isfinite(v).all() for v in net.W.values())
def warm():
    folders()
    net.select('old')
    for m in ('raw','avg','full','d3','band','band3','step','focus'):
        j=weighted(chunk(512,21000000,m),[1])
        if m=='focus':
            h,l=chunk(512,21000100,m,True)
            v=weighted([h,l],[.3,.7])
    t=[]
    for j in range(9):
        s=time.perf_counter()
        weighted(chunk(512,21000200+100*j,'raw'),[1])
        t.append(time.perf_counter()-s)
    record('raw_cost',dict(seconds=t,price=np.median(t)/512))
def trial(rep,mode):
    t0=time.perf_counter()
    net.select('old')
    p,K,charge=proposal(mode,rep)
    if 0<p.m<T:
        p=Plan(int((budget(CSTEP*T)-charge)/price()),0,0.,0.,0.)
    pilot=time.perf_counter()-t0
    start_weights(rep)
    states=[{k:np.zeros_like(v) for k,v in net.W.items()} for j in range(2)]
    cheap=Pool(mode,rep,False)
    both=Pool(mode,rep,True)
    total=pilot;t=0;timing=[];wall=None
    while t<T or total<=LIMIT:
        previous=clone()
        tick=time.perf_counter()
        j=gradient_step(p,mode,t,cheap,both)
        update(t,j,states)
        dt=time.perf_counter()-tick
        n,m=amounts(p,t)
        if total<=LIMIT<total+dt:wall=(t,total,previous)
        total+=dt;t+=1
        timing.append(dict(rep=rep,mode=mode,t=t,step_seconds=dt,elapsed=total,n=n,m=m,n_generated=512*cheap.draws,m_generated=512*both.draws))
        if t==T:fixed=(t,total,clone())
        if t>=900:raise RuntimeError('Abnormally many updates')
    rows=[]
    for tag,(steps,seconds,w) in [('wall',wall),('fixed',fixed)]:
        assert steps>0
        rows.append(dict(rep=rep,mode=mode,tag=tag,steps=steps,seconds=seconds,online_pilot=pilot,
            K=K,calib_charge=charge,n=p.n,m=p.m,lam=p.lam,beta=p.beta))
        np.savez_compressed(LEARN/(f'{rep}_{mode}_{tag}.npz'),**w)
    print('rep',rep,mode,wall[0],round(wall[1],2),round(fixed[1],2),round(p.lam,3),flush=True)
    return rows,timing
def run():
    warm()
    rng=np.random.default_rng(21001234)
    rows=[];times=[]
    for j in range(TRAINREPS):
        for mode in rng.permutation(ARMS):
            ix,tt=trial(j,str(mode))
            rows.extend(ix);times.extend(tt)
            save('runs',rows)
        save('runtime',times)
def check():
    net.select('old')
    rng=np.random.default_rng(21011000)
    e=0.;decisions=[]
    x=chunk(101,21011200,'avg')[0]
    for mode in ('full','shrink','focus'):
        h,l=chunk(15,21011000,mode,True)
        for i in range(4):
            z=rng.uniform(0,1);beta=rng.uniform(.3,1.2)
            q=Plan(len(x[0])*T,15*T,z,beta,0.)
            class Test:
                def __init__(self,a):self.a=a
                def take(self,n):
                    assert len(self.a[0][0])==n
                    return self.a
            j=gradient_step(q,mode,1,Test([x]),Test([h,l]))
            a,b,c=[net.gradient(t) for t in [h,l,x]]
            ref=c+z*P*(a-b) if mode=='focus' else combine(Plan(101,15,z,beta,0.),a,b,c)
            e=max(e,abs(ref-j).max())
        po=Pool(mode,0,True)
        # Unit tests use reserved seeds, disjoint from learning and assessment.
        po.base=21012000
        u=po.take(400);v=po.take(144)
        for i in range(2):
            for j in range(2):
                ref=np.concatenate([chunk(512,21012000+100*b,mode,True)[i][j] for b in range(2)])
                assert np.array_equal(np.concatenate([u[i][j],v[i][j]]),ref[:544])
    assert e<5.e-12,e
    for n in (0,1,319,320,2345):
        q=Plan(31233,n,0.,1.,0.)
        if 0<n<T:continue
        assert np.array_equal(np.sum([amounts(q,t) for t in range(T)],0),[q.n,q.m])
    record('learn_check',dict(mixed_gradient_error=e,buffer_exact=True))
    print(e)
if __name__=='__main__':
    check()
    if '--run' in sys.argv:run()
