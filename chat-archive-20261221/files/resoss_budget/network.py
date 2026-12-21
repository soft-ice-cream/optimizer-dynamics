"""Fast exact active branch of the old affine GRU, float64 after input encoding."""
from levels import *
from features import norm_amp,relative_amp,pair
import readout
DEFAULT={k:v.copy() for k,v in W.items()}
def select(which):
    if which=='old':w={k:v.copy() for k,v in DEFAULT.items()}
    else:
        with np.load(OUT/('net_'+which+'.npz')) as data:w={k:data[k].astype(float) for k in data.files}
    assert w.keys()==DEFAULT.keys()
    W.update(w)
def encode_history(past):
    x,y=past.transpose(2,0,1)
    a,v=unit(x),unit(y)
    nx,ny=norm_amp(x),norm_amp(y)
    ax,ay=relative_amp(x,nx),relative_amp(y,ny)
    ratio=np.log(nx/ny).clip(-4,4)
    def delta(z):
        return np.column_stack([np.zeros(len(z)),z[:,1:]*z[:,:-1].conj()])
    s=a*a[:,[-1]].conj();z=v*v[:,[-1]].conj()
    # All histories have continuous nonzero measurements, as in the original model.
    f=np.concatenate([pair(s),pair(z),pair(delta(a)),pair(delta(v)),ax[:,:,None],ay[:,:,None],
        np.broadcast_to(ratio[:,None,:],(*a.shape,1)),pair(z*s.conj()**2),pair(delta(v*a.conj()**2))],-1)
    t=np.array(GRID,dtype=float)
    t=np.stack([t/8,np.log2(t)/3,np.sqrt(t/8)],-1).astype('f').astype(float)
    A=a[:,[-1]]**2;B=v[:,[-1]]
    anchor=np.stack([A.conj(),B.conj(),A*B.conj()],-1)
    return f.astype('f').astype(float),np.broadcast_to(t,(len(past),4,3)),anchor

def model(past):
    x,t,anchor=encode_history(past)
    h=np.zeros((len(x),32))
    def gru(k):return W['encoder.'+k+'_l0']
    a,b=gru('weight_ih'),gru('weight_hh')
    steps=[]
    for j in range(x.shape[1]):
        u=x[:,j]@a.T+gru('bias_ih');v=h@b.T+gru('bias_hh')
        r,z=np.split(expit(u[:,:64]+v[:,:64]),2,1)
        n=np.tanh(u[:,64:]+r*v[:,64:])
        steps.append((x[:,j],h,r,z,n,v[:,64:]))
        h=(1-z)*n+z*h
    y=np.concatenate((np.repeat(h[:,None],4,axis=1),t),-1)
    layers=[]
    for k in [0,2,4]:
        u=W[f'head.body.{k}.weight']
        pre=y@u.T+W[f'head.body.{k}.bias']
        layers.append((y,u,pre))
        y=pre if k==4 else pre*expit(pre)
    y=y.reshape(len(h),4,2,2)
    y=y/np.sqrt(1.+(y*y).sum(-1,keepdims=True))
    d,g=(y[...,0]+1j*y[...,1]).transpose(2,0,1)
    return d,g,anchor,(steps,layers,b)

def mean_grad(d,g,tape,m,scale=1.):
    steps,layers,b=tape
    A,B,C=m.transpose(2,0,1)
    err=np.stack([scale*d+g*A-B,scale*g+d*A.conj()-C],-1)
    u=(.5/len(d))*np.stack([err.real,err.imag],-1)
    n=len(d)
    y=layers[-1][2].reshape(n,4,2,2)
    norm=1+(y*y).sum(-1,keepdims=True)
    v=((u-y*(y*u).sum(-1,keepdims=True)/norm)/np.sqrt(norm)).reshape(n,4,4)
    J=[]
    def outer(v,x):
        v=v.reshape(-1,v.shape[-1]);x=x.reshape(-1,x.shape[-1])
        J.extend([(v.T@x).ravel(),v.sum(0)])
    for i,(x,w,pre) in enumerate(reversed(layers)):
        if i:
            sig=expit(pre)
            v*=sig*(1+(1-sig)*pre)
        outer(v,x)
        v=v@w
    v=v[:,:,:32].sum(1)
    ins=[];rec=[]
    for x,h,r,z,u,wh in reversed(steps):
        dn=v*(1-z)*(1-u*u)
        dr=dn*wh*r*(1-r)
        dz=v*(h-u)*z*(1-z)
        ins.append(np.concatenate([dr,dz,dn],-1))
        rec.append(np.concatenate([dr,dz,dn*r],-1))
        v=v*z+rec[-1]@b
    for j,seq in enumerate((ins,rec)):
        outer(np.stack(seq),np.stack([step[j] for step in reversed(steps)]))
    return np.concatenate(J)
def gradient(data,individual=False):
    past,m=data
    d,g,rot,tape=model(past)
    return (gradients if individual else mean_grad)(d,g,tape,m*rot)
def batch(n,seed,stress,hm='step',mode=None,alpha=1.,eps=EPS):
    data=sample(n,seed,stress,hm,mode,eps)
    if not hm or not mode:return gradient(data)
    (x,y),(a,b)=data
    if a is None:
        d,g,rot,tape=model(x)
        return mean_grad(d,g,tape,(y-alpha*b)*rot,1.-alpha)
    return gradient((x,y))-alpha*gradient((a,b))
def pack(j):
    """Convert the flat VJP back to PyTorch parameter names."""
    names=['head.body.'+str(i)+'.'+t for i in (4,2,0) for t in ('weight','bias')]
    names+=['encoder.'+t+'_'+i+'_l0' for i in ('ih','hh') for t in ('weight','bias')]
    out={};k=0
    for name in names:
        n=W[name].size;out[name]=j[k:k+n].reshape(W[name].shape);k+=n
    assert k==len(j)==7044
    return out
