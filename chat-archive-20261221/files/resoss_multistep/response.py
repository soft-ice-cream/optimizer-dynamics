"""Directional jets of the entire nonlinear empirical update at zero noise."""
from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'resoss_training'))
from replay import torch,np,device,parts,grad,loss
OUT=P/'out'
def mat(r,x,g,h,d):
    return torch.cat(((x.transpose(1,2)@g).flatten(1),(h.transpose(1,2)@d).flatten(1),d.sum(1)),1)/r
def jets(t,u,w,x,y):
    # Polynomial coefficients, with the factor 1/2 absorbed into w.
    A,C=parts(t);U,V=parts(u);W,D=parts(w)
    ct,vt,dt=[z[:,:-1].transpose(1,2) for z in (C,V,D)]
    h=(x@A).tanh();a=x@U;b=x@W
    f=1-h*h
    h1=f*a;h2=f*(b-h*a*a)
    p=(h@C[:,:-1]+C[:,None,-1,:]).softmax(-1)
    d=p-y
    z1=h1@C[:,:-1]+h@V[:,:-1]+V[:,None,-1,:]
    z2=h2@C[:,:-1]+h1@V[:,:-1]+h@D[:,:-1]+D[:,None,-1,:]
    z1=z1-(p*z1).sum(2,keepdim=True)
    d1=p*z1
    z2c=z2+.5*z1.square()
    d2=p*(z2c-(p*z2c).sum(2,keepdim=True))
    second=((d*z2+.5*d1*z1).sum(2)).mean(1)
    q=d@ct;q1=d1@ct+d@vt;q2=d2@ct+d1@vt+d@dt
    f1=-2*h*h1;f2=-2*h*h2-h1.square()
    n=x.shape[1]
    g0=mat(n,x,f*q,h,d)
    g1=mat(n,x,f*q1+f1*q,h,d1)
    g2=mat(n,x,f*q2+f1*q1+f2*q,h,d2)
    def mixed(hh,dd):
        return torch.cat(((hh.transpose(1,2)@dd).flatten(1),torch.zeros_like(dd[:,0]).expand(len(hh),-1)),1)/n
    g1[:,65*24:]+=mixed(h1,d)
    g2[:,65*24:]+=mixed(h1,d1)+mixed(h2,d)
    shift=(g0*w).sum(1)
    return g0,g1,g2,shift,second-shift

def runone(r,m,k,n=128,double=False):
    dtype=torch.float64 if double else torch.float32
    def tensor(x):return torch.as_tensor(x,device=device,dtype=dtype)
    with np.load(OUT/'digits.npz')as d:
        x,y=[tensor(d[a])for a in ('x','y')]
    with np.load(OUT/f's_{r}_{m}_{k}.npz')as d:
        orig,vel,axis=[tensor(a)for a in (d['t'],d['v'],d['U'][:,0].copy())]
        beta,eta=float(d['beta']),float(d['eta'])
        idx=np.random.default_rng(int(d['seed'])).integers(len(x),size=(32,128,32))
        ind=torch.as_tensor(idx[:,:n],device=device)
    # Two deterministic prefixes, batched coefficient probes around each one.
    X=x[None];Y=y[None]
    outputs=[];errors=[]
    for init in (vel,vel-axis*(vel@axis)):
        t=orig[None];v=init[None]
        u,w,du,dw=[torch.zeros((n,len(orig)),device=device,dtype=dtype)for j in range(4)]
        if double:
            eps=.0005
            dirs=[(t,v),(t,v)]
        out=[]
        for j in range(33):
            g,g1,g2,shift,variance=jets(t,u,w,X,Y)
            if j>0:
                out.append(torch.stack((loss(t,X,Y).expand(n),shift,variance),1))
                if double and j in (1,3,8,16,32):
                    a,b=[a for a,_ in dirs]
                    err1=((a-b)/(2*eps)-u).abs().max()
                    err2=(((a+b)*.5-t)/eps**2-w).abs().max()
                    err3=(((loss(a,X,Y)+loss(b,X,Y))*.5-loss(t,X,Y))/eps**2-shift-variance).abs().max()
                    errors.append([float(e)for e in (err1,err2,err3)])
            if j==32:break
            xb,yb=x[ind[j]],y[ind[j]]
            gb,gb1,*_=jets(t,u,w,xb,yb)
            if double:
                def step(tt,vv,a):
                    gg=grad(tt,X,Y)
                    new=beta*vv-eta*(gg+a*(grad(tt,xb,yb)-gg))
                    return tt+new,new
                dirs=[step(tt,vv,a)for (tt,vv),a in zip(dirs,(eps,-eps))]
            v=beta*v-eta*g
            du=beta*du-eta*(g1+gb-g)
            dw=beta*dw-eta*(g2+gb1-g1)
            t=t+v;u=u+du;w=w+dw
        outputs.append(torch.stack(out))
    A=torch.stack(outputs).cpu().numpy()
    assert np.isfinite(A).all()
    if double:
        e=np.array(errors).max(0)
        print('check',r,m,k,'max errors',e,flush=True)
        assert e.max()<1e-4
        return A
    np.savez(OUT/f'jet_{r}_{m}_{k}.npz',ref=A[:,:,0,0],shift=A[:,:,:,1],variance=A[:,:,:,2])
if __name__=='__main__':
    tic=time.perf_counter()
    for m in range(3):
        runone(0,m,50,3,True)
    if 'check' not in sys.argv:
        for r in range(4):
            for m in range(3):
                for k in (50,250,750):
                    runone(r,m,k)
                print(r,m,round(time.perf_counter()-tic,2),flush=True)
