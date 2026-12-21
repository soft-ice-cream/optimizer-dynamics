"""Conditional first moment on the circle from a mixture over slow coordinates and local drifts."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from nets import cm,MLP,Encoder
from features import HYP
TAU=2*math.pi
class Joint(nn.Module):
    """One Gaussian in the unwrapped reference and residual phase per discrete hypothesis.

    The conditional first moment of the target is integrated over, rather than rounded
    to, a single winding number. Covariances are parameterised in triangular form.
    """
    def __init__(self,kind='joint',width=64):
        super().__init__()
        self.kind=kind
        self.width=width
        assert kind in ('joint','joint0','jointdrift','jointself','jointconst','jointgru','jointmap','jointiid',
                        'jointphase','jointwrong')
        self.n=2*HYP
        self.orbit=(kind=='jointgru')
        if self.orbit:self.seq=Encoder(15,width,'aligned')
        self.head=MLP(104+(width if self.orbit else 0),width,self.n*(10 if kind=='jointdrift' else 8))
        self.register_buffer('shift',torch.arange(-4,5,dtype=torch.float32)*TAU)
    def forward(self,d,details=False):
        h=d['h'][...,None]
        b,t,_=h.shape
        kind=self.kind
        def across(x):return x[:,None,:].expand(-1,t,-1)
        ctx=[across(d['hist']),d['evidence'][...,:1]]
        if self.orbit:ctx.append(across(self.seq(d['aligned'])))
        u=self.head(torch.cat(ctx,-1)).reshape(b,t,-1,self.n)
        logits=u[:,:,0]
        if kind=='jointself':
            logits=torch.cat([logits[...,:HYP],torch.full_like(logits[...,HYP:],-90.)],-1)
        # Marginal variance of reference and conditional variance of residual.
        R0,V0,R1,V1,R2,V2=F.softplus(u[:,:,1:7]-u.new_tensor([3.,3.,2.7,2.7,5.,5.])[None,None,:,None]).unbind(2)
        R=R0+.0025
        V=V0
        if kind!='jointconst':
            R=R+h*R1+h*h*R2
            V=V+h*V1+h*h*V2
        R=R.clamp(max=12.)
        shift=self.shift if kind!='jointmap' else self.shift[4:5]
        coeff=(3.0 if kind=='jointself' else 1.)*u[:,:,7].tanh()
        if kind=='joint0':coeff=coeff*0
        if kind=='jointiid':R=torch.full_like(R,12.)
        # Dominant phase of the reference for the same history and drift window.
        ref=d['intercept'][:,2]
        anchor=torch.atan2(ref[...,1],ref[...,0])
        w=d['slope'][:,2]
        xm=(anchor[:,None]+h*w[:,None]).repeat(1,1,2)
        f=d['future'];xf=torch.atan2(f[...,1],f[...,0])
        pred=d['cand']
        if kind=='jointdrift':
            xm=xm+.12*torch.tanh(u[:,:,8])*h
            drift=.12*torch.tanh(u[:,:,9])*h
            pred=cm(pred,torch.stack([drift.cos(),drift.sin()],-1))
        delta=torch.remainder(xf[...,None]-xm+math.pi,TAU)-math.pi
        z=delta[...,None]+shift
        ref_ok=(f.square().sum(-1)>.5)[...,None,None]
        logp=logits[...,None]-.5*(R.log()[...,None]+z.square()/R[...,None])
        # A silent reference has no defined phase, so leave the reference-conditioned
        # hypotheses at zero and integrate the reference noise in the self terms.
        logp=torch.where(ref_ok,logp,logits[...,None].expand_as(logp))
        mass=logp.flatten(-2).softmax(-1).view_as(logp)
        angle=coeff[...,None]*z
        dispersion=torch.where(ref_ok[...,0],V,V+coeff.square()*R)
        mag=mass*torch.exp(-.5*dispersion[...,None])
        angle=torch.where(ref_ok,angle,0.)
        correction=torch.stack(((mag*angle.cos()).sum(-1),(mag*angle.sin()).sum(-1)),-1)
        estimate=cm(pred,correction).sum(2)
        if details:return dict(pred=estimate,weights=mass.sum(-1),R=R,V=V,coeff=coeff,logits=logits,cand=pred)
        return estimate
