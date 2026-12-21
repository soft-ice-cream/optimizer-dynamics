"""Independent gradient and value tests for all finite-clock corrections."""
from quotient_mle import *
from quotient_finite import finite
def check(device='cuda'):
    import torch
    out=[]
    torch.set_num_threads(1)
    for m,i in ((3,2),(2,6),(3,8),(1,2)):
        d=design(m,i)
        a=load(file(m,i))['train'];p=load(cache(m,i))
        n=192;rng=np.random.default_rng(3710000000+m+i*10)
        shape=rng.normal(size=(n,4));shape/=np.sqrt(inner(shape,shape))[:,None]
        rho=np.exp(rng.uniform(-5.,6.,n)) if d.nu else np.zeros(n)
        p['speed']=shape*rho[:,None]
        p['standard']=rng.normal(size=n)
        opts=['plain','clock_full','clock_microphase','project_full','along_microphase']
        _,g=tensors(a,p,d,n,opts,device,True,0.,True)
        theta=rng.normal(size=(n,14))*.15
        v=torch.tensor(np.tile(theta[None],(len(opts),1,1)),device=device,requires_grad=True)
        h=torch.tensor(rng.normal(size=v.shape),device=device)
        fn=lambda t:objective(t,g,slice(None),True)
        f=fn(v)
        grad=torch.autograd.grad(f.sum(),v)[0]
        eps=1.e-5
        fd=((fn(v+eps*h)-fn(v-eps*h))/(2.*eps)-(grad*h).sum(-1)).abs().max().item()
        u,T=invert(transform(theta))
        H=T+np.eye(4)-outer(u,u)
        z=p['speed'];w=p['standard']
        P=np.linalg.inv(H+outer(z,z));P0=np.linalg.inv(np.eye(4)+outer(z,z))
        S=mv(P,u)
        for j,key in enumerate(('full','microphase'),1):
            D=a['raw'][:n]-a[key][:n]
            b,C=invert(D)
            B=z*w[:,None]
            C+=cross(B,b)+outer(B,B)-outer(z,z)
            direct=inner(S,b+B)-.5*((P-P0)*C).sum((1,2))
            err=abs(direct-(f[j]-f[0]).detach().cpu().numpy()).max()
            a0=torch.zeros_like(v,requires_grad=True)
            t=torch.autograd.grad(fn(a0).sum(),a0)[0].cpu().numpy()
            pred=finite(D,z,w)
            pred[:,4:8]*=-np.sqrt(2.)
            pred[:,8:]*=-1.
            diff=abs(t[j]-t[0]-pred).max()
            row=dict(m=m,i=i,key=key,value=err,gradient=fd,score=diff)
            print(row,flush=True);out.append(row)
            assert err<2.e-8 and diff<1.e-8 and fd<5.e-6
    save('quotient_clock_check',out)
if __name__=='__main__':check(*sys.argv[1:])
