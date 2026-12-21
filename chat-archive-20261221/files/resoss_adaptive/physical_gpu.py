"""Double-precision implementation of reference/physics/generate.py for large calibration banks.
The parameter and measurement draws use the CPU law, the four innovations use torch.Generator.
"""
from common import *
from systems import params,noise,high
import torch

def arguments(p,eps,device):
    def send(a):return torch.as_tensor(np.ascontiguousarray(a),device=device)
    dt=eps/32
    decay=np.exp(-2*p['gamma']*dt)
    kick=.5*dt*p['kappa']
    amp=np.sqrt(p['force']*(1.-decay**2))
    beta=p['clock']*np.sqrt(dt)
    phase=4*np.pi/32+dt*p['delta']
    return [send(a) for a in (*p['q'].T,*p['p'].T,kick,*decay.T,*amp.T,beta,phase,p['shared'])]
def integrate(inputs,u):
    x,y,v,w,k,ax,ay,sx,sy,b,phase,shared=inputs
    out=[]
    for j in range(12):
        if j:
            for r in range(32):
                ex,ey,c1,c2=u[(j-1)*32+r].unbind(0)
                h=k*x
                v=(v-2*h*y)*ax+sx*ex
                w=(w-h*x)*ay+sy*ey
                f=2*np.pi/32+b*c1
                g=phase+2*b*torch.where(shared,c1,c2)
                cf,sf=f.cos(),f.sin();cg,sg=g.cos(),g.sin()
                x,v=x*cf+v*sf,v*cf-x*sf
                y,w=y*cg+w*sg,w*cg-y*sg
                h=k*x
                v=v-2*h*y
                w=w-h*x
        out.append(torch.stack([torch.complex(x,-v),torch.complex(y,-w)],-1))
    return torch.stack(out,1)*(2.**-.5)
def parameters(n,s,eps,on,lam):
    p=params(n,s,False)
    p['nonlinear'][:]=on
    p['kappa']=np.random.default_rng(s+8).uniform(.28,.96,n)*np.random.default_rng(s+9).choice([-1.,1.],n)*on*lam
    return p
def simulate(n,s,eps,on,lam,device):
    p=parameters(n,s,eps,on,lam)
    g=torch.Generator(device=device).manual_seed(s+1)
    e=torch.randn((352,4,n),device=device,dtype=torch.float64,generator=g)
    a=integrate(arguments(p,eps,device),e).cpu().numpy()
    assert np.isfinite(a).all() and (abs(a)**2).sum(2).max()<200.
    return a+noise(p,s+2,12)
def verify(device):
    errors=[]
    for t,(eps,on) in enumerate([(.06,False),(.06,True),(.015,True)]):
        n=512;s=459000000+100*t
        p=parameters(n,s,eps,on,1.)
        u=np.random.default_rng(s+1).standard_normal((352,n,4))
        out=integrate(arguments(p,eps,device),torch.as_tensor(np.ascontiguousarray(u.transpose(0,2,1)),device=device))
        target=high(p,s+1,eps,11,False)[0]
        errors.append(abs(out.cpu().numpy()-target).max())
    assert max(errors)<5.e-11
    t=time.perf_counter()
    x=simulate(32768,459010000,.06,True,1.,device)
    assert abs(x).mean()>.25
    result=dict(device=device,pathwise=errors,seconds=time.perf_counter()-t,version=str(torch.__version__),
                gpu=torch.cuda.get_device_name() if device=='cuda' else None)
    print(result)
    record('physical_device',result)
if __name__=='__main__':verify('cuda' if torch.cuda.is_available() else 'cpu')
