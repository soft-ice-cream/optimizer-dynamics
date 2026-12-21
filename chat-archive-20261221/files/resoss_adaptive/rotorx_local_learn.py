"""Learning an action-weighted angular attenuation from independent records."""
from rotorx_local import *
import rotorx_triangle as tri
from rotorx_pair import simulate,frequency
from rotorx_shared_learn import estimate,NODES,MASS
from numpy.polynomial.legendre import leggauss
def target(u,scale,sign,law):
    q=frequency(u,scale,sign)
    power=np.exp(.04)
    if law=='window':
        b,w=leggauss(40)
        f=(np.arange(8)+.5)/8.-.5
        phase=np.exp((.5*q[:,None,None]+1j*1.7*b[None,:,None])*f)
        power*=((abs(phase.mean(2))**4)@(w*.5))*np.exp(-2.*.16**2)
    return power*np.exp(-q)*(-np.expm1(-2*q))
def profile(x):
    a=tri.fields(x)
    D,F=products(x,True)
    # Instantaneous periodograms and normalized phase differences.
    power=np.mean(np.sum(abs(x)**2,axis=-1),axis=1)
    vec=x/np.maximum(1.e-14,np.linalg.norm(x,axis=-1,keepdims=True))
    P=products(vec)
    w=graph()[1]
    links=unit(np.einsum('nhi,nhi->nh',x[:,1:],x[:,:-1].conj()))
    angle=np.angle(links[:,1:]*links[:,:-1].conj())
    var=.5*np.mean(angle*angle,axis=1)
    v=dict(raw=a['values']['raw'],self=a['values']['self'],unmatched=a['values']['main'],
       cumulant=a['values']['clock'],single=a['values']['one'],unmatched_avg=a['values']['uniform'],
       uniform=D@w,balanced=D@analytic(1.),white=D@analytic(0.),strong=D@analytic(10.),
       matrix=F@w,matrix_balanced=F@analytic(1.),sphere=(D+F)@analytic(1.)*.5,
       phase=(P@w)*power**2,direct=power**2*np.exp(-var)*(-np.expm1(-2.*var)),
       D=D,F=F,null=a['controls'])
    return v
def features(x):
    a=mixed([profile(x[sl])for sl in parts(len(x),256)])
    D=a.pop('D');F=a.pop('F');N=a.pop('null')
    a['unmatched_fit']=tri.crossfit(a['unmatched'],N)
    a['fitted']=crossfit(D)
    a['fitted_matrix']=crossfit(F)
    a['fitted_sphere']=crossfit(.5*(F+D))
    A,w,Z=graph()
    J=np.concatenate([D@Z,F@Z,(D-F)@w[:,None]],axis=1)
    a['joint']=tri.crossfit(.5*(F+D)@w,J,reg=.04)
    if not np.isfinite(np.array(list(a.values()))).all():raise ArithmeticError('readout')
    return a
def derive(n,law,q,scale,sign,seed):
    rng=np.random.default_rng(seed);u=[];data=[]
    for sl in parts(n,512):
        control,_,raw=simulate(sl.stop-sl.start,rng,q,sign,law,expose=True)
        # Keep only the first acquisition at each exogenous input.
        y=raw['signal'][:,0]+scale*raw['noise'][:,0]
        u.append(control);data.append(y)
    return np.concatenate(u),np.concatenate(data)
def trial(n,law,q,scale,sign,seed,nets=()):
    u,x=derive(n,law,q,scale,sign,seed)
    y=features(x)
    z=estimate(u,y,nets,seed)
    true=target(NODES,q,sign,law)
    return {k:MASS@((v-true)**2)for k,v in z.items()}
PILOT=(('white',.01,.1),('white',.01,1.),('white',.1,.1),('white',.1,1.),
       ('colored',.01,.1),('colored',.01,1.),('colored',.1,.1),('colored',.1,1.),
       ('window',.01,.1),('window',.01,1.),('window',.1,.1),('window',.1,1.),('swap',.1,1.))
def pilot(n=768):
    rows=[]
    for j,(law,q,s)in enumerate(PILOT):
        a=[];begin=time.perf_counter()
        for i in range(12):
            seed=2316101000+100*j+i
            a.append(trial(n,law,q,s,2*(i%2)-1,seed))
        z={k:np.mean([v[k]for v in a])for k in a[0]}
        for k,e in z.items():rows.append(dict(law=law,q=q,scale=s,key=k,risk=e))
        print(j,law,q,s,round(time.perf_counter()-begin,2),sorted(z,key=z.get)[:3],
           'balanced / uniform',round(z['balanced']/z['uniform'],3),flush=True)
    write('local_pilot',rows)
if __name__=='__main__':pilot()
