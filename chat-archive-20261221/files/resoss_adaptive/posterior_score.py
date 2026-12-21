"""Numerically normalized scalar posterior evaluation with an explicit discrete ODE derivative."""
from posterior_fit import *
from period_core import njit
from math import sqrt,exp,log,erf as merf
import posterior_spline as spl
from scipy.special import ndtr,softmax,logsumexp
STEPS=24
@njit
def velocity(x,t,c):
    r=1./sqrt(2.-t*t)
    w=x*t*r
    e=2.*t*t-1.
    a=c[0]+e*c[1];b=c[2]+e*c[3]
    d=c[4]+e*c[5];f=c[6]+e*c[7]
    val=a+w*(b+w*(.5*d+.25*w*f))
    dv=b+w*(d+.75*w*f)
    wt=r*exp(-.5*w*w)
    return val*wt,wt*t*r*(dv-w*val)
@njit
def path(x,c,steps,reverse):
    h=(-1. if reverse else 1.)/steps
    r=0.;continuous=0.;minimum=1.
    for i in range(steps):
        t=1.+i*h if reverse else i*h
        a,A=velocity(x,t,c)
        b,B=velocity(x+h*a/2,t+h/2,c)
        d,D=velocity(x+h*b/2,t+h/2,c)
        f,F=velocity(x+h*d,t+h,c)
        b1=B*(1.+.5*h*A)
        d1=D*(1.+.5*h*b1)
        f1=F*(1.+h*d1)
        jac=1.+h*(A+2.*(b1+d1)+f1)/6.
        if not jac>0.:raise ArithmeticError('Step has nonpositive derivative. Refine integrator.')
        minimum=min(minimum,jac)
        r+=log(jac)
        continuous+=h*(A+2.*(B+D)+F)/6.
        x+=h*(a+2.*(b+d)+f)/6.
    return x,r,continuous,minimum
@njit
def _flow_values(z,c,steps,nodes,prob):
    n=len(z)
    out=np.zeros((n,6))
    for i in range(n):
        q=z[i];u=c[i]
        v,a,b,minimum=path(q,u,steps,True)
        out[i,0]=.5*(q*q-v*v)+a
        out[i,1]=.5*(1.+merf(v/sqrt(2.)))
        out[i,3]=a-b
        for j,x in enumerate(nodes):
            nx,r,_,p=path(x,u,steps,False)
            minimum=min(minimum,p)
            out[i,2]+=prob[j]*merf(nx/sqrt(2.))
        out[i,4]=minimum
        out[i,5]=path(v,u,steps,False)[0]-q
    return out
def flow_values(z,c,steps=STEPS,degree=24):
    return _flow_values(z,c,steps,*normal_quad(degree))
def spline_values(z,c,nodes=20):
    u,w=pn.grid(nodes)
    gain,pit=spl.numpy(c,ndtr(z))
    # Integrate the CDF in each original bin, which removes knot error.
    width=spl.FLOOR+(1.-spl.BINS*spl.FLOOR)*softmax(c[:,:spl.BINS],axis=-1)
    lo=np.cumsum(width,axis=1)-width
    avg=np.zeros(len(z))
    for j in range(spl.BINS):
        part=lo[:,j:j+1]+.5*width[:,j:j+1]*(1.+u[None,:])
        avg+=width[:,j]*(spl.numpy(c,part)[1]@w)
    return gain,pit,1.-2.*avg
def density_values(z,c,key,amp,nodes=64):
    gain,pit=pn.quadrature_density(key,c,z,amp,n=nodes)
    u,w=pn.grid(nodes)
    d=np.broadcast_to(u,(len(z),nodes))
    r=pn.energy_curve(key,c,amp*d if key=='analytic' else d)
    return gain,pit,softmax(r+np.log(w),axis=1)@u
def mdn_values(z,c):
    gain,pit=pn.gaussian_mixture(c,z)
    logits,mu,w=np.split(c,3,axis=1)
    sd=np.exp(2.5*np.tanh(w/2.5))
    avg=np.sum(softmax(logits,axis=1)*erf(mu/np.sqrt(2.*(1.+sd**2))),axis=1)
    return gain,pit,avg
def evaluate(test,config,refine=True):
    amp=float(test['amp'])
    z=test['z']
    if config is None:
        method='analytic'
        c=pn.analytic_coeff(test['y'])
    else:
        method=str(config['method'])
        c=pn.output(test['y'],config)
    extra=np.zeros(6);extra[4]=1.
    if method=='mdn':
        vals=np.array(mdn_values(z,c)).T
        fine=vals[:128]
    elif method=='spline':
        vals=np.array(spline_values(z,c)).T
        fine=np.array(spline_values(z[:128],c[:128],40)).T
    elif method.startswith('exp') or method=='analytic':
        vals=np.array(density_values(z,c,method,amp)).T
        fine=np.array(density_values(z[:128],c[:128],method,amp,128)).T
    else:
        out=flow_values(z,c)
        vals=out[:,:3]
        extra[3]=np.max(abs(out[:,3]))
        extra[4]=out[:,4].min()
        extra[5]=np.max(abs(out[:,5]))
        fine=flow_values(z[:128],c[:128],STEPS*2,48)[:,:3]
    extra[:3]=np.max(abs(vals[:len(fine)]-fine),axis=0)
    vals[:,2]*=amp
    assert np.isfinite(vals).all() and np.isfinite(extra).all()
    if vals[:,1].min()<-1.e-5 or vals[:,1].max()>1.00001 or abs(vals[:,2]).max()>1.00001*amp:
        raise ArithmeticError('Invalid CDF or posterior mean')
    return vals,extra
def metrics(z,theta):
    v,p,mu=z.T
    n=len(p)
    d=np.sort(p)
    j=np.arange(n)/n
    return np.array([v.mean(),v.std(ddof=1),v.min(),(abs(p-.5)<=.45).mean(),
             p.mean(),p.var(),max((d-j).max(),(j+1./n-d).max()),
             np.mean((mu-theta)**2),np.mean(abs(mu-theta))])
METRICS=['gain','gain_sd','gain_min','coverage90','pit_mean','pit_var','KS','mse','mae']
CHECK=['density','cdf','mean','continuous','min_deriv','roundtrip']
def one(m,u):
    data=load(src(m,u))
    test=select(data,test=True)
    nets=get_models(m,u)
    stats=[];err=[];peek=[];loss=[];times=[]
    for method in NAMES:
        t=time.perf_counter()
        result,audit=evaluate(test,nets.get(method))
        times.append(time.perf_counter()-t)
        stats.append(metrics(result,test['theta']))
        err.append(audit)
        peek.append(result[:128])
        loss.append(result[:,0])
    # Pairing retained within each replication. Sufficient statistics are
    # used across all 24 independent retrains. Keep a sample for inspection.
    gains=np.column_stack(loss)
    extra=dict(peak=np.array([[np.max(seq),np.sum(seq>4)]for seq in (
        data['train']['peak'][:N],data['train']['peak'],data['test']['peak'])]))
    dump(outputs(m,u),dict(m=m,u=u,names=np.array(NAMES),stat=np.array(stats),error=np.array(err),
          check=np.array(peek),z=test['z'][:128],seconds=np.array(times),seed=seed(m,u),
          cov=np.cov(gains,rowvar=False),**extra))
def run(worker=0,total=1):
    missing=0
    for i,(m,u) in enumerate(CASES):
        if i%total!=worker or outputs(m,u).exists():continue
        if not models(m,u).exists():
            missing+=1
            continue
        start=time.perf_counter()
        one(m,u)
        print(m,u,round(time.perf_counter()-start,1),flush=True)
    print('missing models',missing,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
