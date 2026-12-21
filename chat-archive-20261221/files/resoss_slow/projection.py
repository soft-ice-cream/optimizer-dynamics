"""Small network for propagating three circular moments and conditioning by orthogonal projection."""
import torch
from torch import nn
from torch.nn import functional as F
from nets import Encoder,cm,cap,MLP
from features import HYP

def star(a):return torch.stack([a[...,0],-a[...,1]],-1)
def power(z):return z.square().sum(-1,keepdim=True)

def project(means,x,ridge=.02):
    """Return a prediction in the unit disk, a gain coefficient, and the estimated gain in MSE."""
    b,a,c=means.unbind(-2)
    valid=power(x)>.5
    var=(1.-power(a)).clamp_min(0.)
    cross=c-cm(b,star(a))
    # Fix violations of the covariance Schur bound due to estimating the moments separately.
    bound=(var*(1.-power(b)).clamp_min(0.)).clamp_min(1.e-12).sqrt()
    norm=power(cross).clamp_min(1.e-12).sqrt()
    cross=cross*torch.minimum(torch.ones_like(norm),bound/norm)
    gain=cross/(var+ridge).clamp_min(1.e-6)
    gain=torch.where(valid,gain,torch.zeros_like(gain))
    return cap(b+cm(gain,x-a)),gain,(power(gain)*(var+2*ridge)).squeeze(-1)

class Projection(nn.Module):
    def __init__(self,kind='proj',width=64):
        super().__init__()
        self.kind=kind
        assert kind in ('proj','projpure','projonly','projflat','projfree','projwrong','projphase',
                        'projnodrift','projunreg','projgru','projlinoss','projlinear','projdeep',
                        'projdirect','projsoft','projpool','projquad','projtcn','projattention')
        self.seqtype=kind in ('projgru','projlinoss','projdeep','projtcn','projattention')
        self.temporal=kind not in ('projflat','projfree','projdirect')
        self.nin=104+(3 if kind in ('projfree','projdirect') else 0)
        if self.seqtype:
            self.seq=Encoder(15,width,kind[4:] if kind in ('projlinoss','projtcn','projattention') else 'aligned')
            self.nin=(self.nin+width if kind=='projdeep' else width+1)
        self.rates=0 if not self.temporal else (1 if kind=='projlinear' else 2)
        self.nout=3*(HYP*(1+self.rates)+1)
        self.head=MLP(self.nin,width,self.nout if kind!='projdirect' else 6)
        self.ridge=.0 if kind=='projunreg' else .02
    def forward(self,d,details=False):
        h=d['h']
        n,t=h.shape
        ctx=d['hist']
        if self.seqtype:
            seq=self.seq(d['aligned'])
            ctx=torch.cat([ctx,seq],-1) if self.kind=='projdeep' else seq
        parts=[ctx[:,None,:].expand(-1,t,-1),d['evidence'][...,:1]]
        if self.kind in ('projfree','projdirect'):parts.append(d['time'])
        out=self.head(torch.cat(parts,-1)).reshape(n,t,3,-1)
        cand=d['mom_cand']
        if self.kind=='projdirect':
            m=cm(cap(out),cand[...,0,:])
            p=None
        else:
            logp=out[...,:HYP]
            if self.kind=='projnodrift':
                logp=torch.cat([logp[...,:3],torch.full_like(logp[...,3:],-80.)],-1)
            if self.kind=='projpool':
                logp=torch.cat([logp[...,:1],torch.full_like(logp[...,1:],-80.)],-1)
            damp=0.
            if self.rates>0:damp=F.softplus(out[...,HYP:2*HYP]-2.75)*h[...,None,None]
            if self.rates>1:damp=damp+F.softplus(out[...,2*HYP:3*HYP]-5.)*h[...,None,None].square()
            if self.kind=='projsoft':
                p=torch.cat([logp,out[...,-1:]],-1).softmax(-1)[...,:HYP]*torch.exp(-damp)
            else:
                p=torch.cat([logp-damp,out[...,-1:]],-1).softmax(-1)[...,:HYP]
            m=(cand*p[...,None]).sum(-2)
        y,g,improvement=project(m,d['xobs'],self.ridge)
        if details:return dict(pred=y,weights=p,moments=m,gain=g,improvement=improvement)
        return y
    def objective(self,d,y):
        r=self(d,details=True)
        obs=d['xobs']
        labels=torch.stack([y,obs,cm(y,star(obs))],-2)
        aux=(r['moments']-labels).square().sum(-1).mean((1,2))
        main=(r['pred']-y).square().sum(-1).mean(1)
        if self.kind=='projpure':return aux
        if self.kind=='projonly':return main
        return main+(.25 if self.kind=='projquad' else 1.)*aux
