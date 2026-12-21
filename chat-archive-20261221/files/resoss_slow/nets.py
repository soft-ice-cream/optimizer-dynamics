"""Neural readouts for the same masked harmonic inputs. All outputs are complex unit-disk points."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from features import HYP
NEURAL=('raw','aligned','tcn','attention','direct','blend','flat','moments','selection',
        'self','nodrift','relative','plain','linear','fast','nogate','noamp','misspec','onlyhist','hybrid')
def cm(x,y):
    a,b=x.unbind(-1);c,d=y.unbind(-1)
    return torch.stack((a*c-b*d,a*d+b*c),-1)
def cap(x):
    return x/(x.square().sum(-1,keepdim=True).clamp_min(1.).sqrt())
class MLP(nn.Module):
    def __init__(self,p,h,m):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(p,h), nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,m))
    def forward(self,x):return self.body(x)
class OscLayer(nn.Module):
    """Real diagonal LinOSS-IMEX recurrence with an exact finite convolution on the prefix."""
    def __init__(self,h):
        super().__init__()
        self.norm=nn.LayerNorm(h)
        self.drive=nn.Linear(h,h,bias=False)
        self.read=nn.Linear(h,h)
        self.glu=nn.Sequential(nn.Linear(h,2*h),nn.GLU())
        self.angle=nn.Parameter(torch.linspace(-3.,2.4,h))
        self.skip=nn.Parameter(torch.ones(h))
    def forward(self,x):
        u=self.norm(x)
        theta=(.025+3.*self.angle.sigmoid())[:,None]
        j=torch.arange(1,x.shape[1]+1,device=x.device)
        kernel=.25*torch.sin(theta*j)/torch.sin(theta)
        a=self.drive(u).transpose(1,2)
        y=F.conv1d(F.pad(a,(x.shape[1]-1,0)),kernel.flip(-1)[:,None],groups=x.shape[-1])
        return x+self.glu(F.gelu(self.read(y.transpose(1,2))+self.skip*u))
class Encoder(nn.Module):
    def __init__(self,n,h,kind):
        super().__init__()
        self.kind=kind
        if kind=='linoss':
            self.osc=nn.Sequential(nn.Linear(n,h),OscLayer(h),OscLayer(h),nn.LayerNorm(h))
        elif kind=='tcn':
            self.conv=nn.Sequential(nn.Conv1d(n,h,3,padding=1),nn.SiLU(),
                nn.Conv1d(h,h,3,dilation=2,padding=2),nn.SiLU(),
                nn.Conv1d(h,h,3,dilation=4,padding=4),nn.SiLU(),nn.AdaptiveAvgPool1d(1))
        elif kind=='attention':
            self.first=nn.Linear(n,h)
            self.emb=nn.Parameter(.1*torch.randn(1,12,h))
            self.layers=nn.ModuleList([nn.TransformerEncoderLayer(h,4,2*h,.05,activation='gelu',
                                             batch_first=True,norm_first=True) for _ in range(2)])
        else:self.rnn=nn.GRU(n,h,batch_first=True)
    def forward(self,x):
        if self.kind=='linoss':return self.osc(x)[:,-1]
        if self.kind=='tcn':return self.conv(x.transpose(1,2)).squeeze(-1)
        if self.kind=='attention':
            z=self.first(x)+self.emb
            for l in self.layers:z=l(z)
            return z[:,-1]
        return self.rnn(x)[1][0]
BASE=('raw','aligned','tcn','attention','linoss')
class Memory(nn.Module):
    """The decoder is shared at all requested lags. No access to unobserved query frames."""
    def __init__(self,kind='selection',width=64):
        super().__init__()
        assert kind in NEURAL or kind in BASE or kind in ('grublend','linblend','gruprior','linprior')
        self.kind=kind
        self.width=width
        if kind in BASE:
            n=11 if kind=='raw' else 15
            self.seq=Encoder(n,width,kind)
            self.head=MLP(width+(6 if kind=='raw' else 8),width,2 if kind=='raw' else 4)
            return
        self.seqonly=kind in ('grublend','linblend','gruprior','linprior')
        if kind=='hybrid' or self.seqonly:self.seq=Encoder(15,width,'linoss' if kind.startswith('lin') else 'aligned')
        self.rates=0 if kind in ('blend','flat','direct','plain','nogate','grublend','linblend') else (1 if kind=='linear' else 2)
        self.insert_time=kind in ('blend','direct','plain','nogate','grublend','linblend')
        self.ninputs=103+(0 if kind=='onlyhist' else 13)+(3 if self.insert_time else 0)
        if kind=='hybrid':self.ninputs+=width
        if self.seqonly:self.ninputs=width+(8 if self.insert_time else 1)
        extra=(2*HYP if kind=='fast' else 0)
        self.head=MLP(self.ninputs,width,4 if kind=='direct' else
                    2 if kind=='plain' else (1+self.rates)*2*HYP+1+extra)
    def forward(self,d,details=False):
        kind=self.kind
        b,t=d['h'].shape
        def expand(x):return x[:,None,:].expand(-1,t,-1)
        if kind in BASE:
            raw=kind=='raw'
            a=expand(self.seq(d['raw' if raw else 'aligned']))
            z=self.head(torch.cat((a,d['query' if raw else 'aligned_query']),-1))
            v=z[...,:2] if raw else z[...,:2]+cm(z[...,2:],d['rfk'])
            return cap(cm(v,d['v0'][:,None,:]))
        ctx=[expand(d['hist'])]
        if kind!='onlyhist':ctx.append(d['evidence'])
        if self.insert_time:ctx.append(d['time'])
        if kind=='hybrid':ctx.append(expand(self.seq(d['aligned'])))
        if self.seqonly:ctx=[expand(self.seq(d['aligned'])),d['aligned_query'] if self.insert_time else d['evidence'][...,:1]]
        out=self.head(torch.cat(ctx,-1))
        if kind=='direct':
            return cap(cm(out[...,:2]+cm(out[...,2:],d['rfk']),d['v0'][:,None]))
        c=d['cand']
        if kind=='plain':
            p=torch.softmax(torch.cat([out,torch.zeros_like(out[...,:1])],-1),-1)
            return (c[:,:,[0,HYP]]*p[...,:2,None]).sum(-2)
        count=2*HYP
        logits=out[...,:count+1]
        if kind=='self':logits=torch.cat([logits[...,:HYP],torch.full_like(logits[...,HYP:count],-80),logits[...,count:]],-1)
        if kind=='relative':logits=torch.cat([torch.full_like(logits[...,:HYP],-80),logits[...,HYP:]],-1)
        if kind=='nodrift':
            keep=torch.arange(count+1,device=logits.device)%HYP<3
            logits=logits.masked_fill(~keep,-80)
        if kind=='nogate':
            # Unconstrained signed correction coefficients, test for the cost of convexity.
            return cap((c*(out[...,:count]/math.sqrt(count)).unsqueeze(-1)).sum(-2))
        h=d['h'][...,None]
        if self.rates:
            rates=F.softplus(out[...,count+1:2*count+1]-2.75)
            attenuation=rates*h
            if self.rates>1:
                dispersion=F.softplus(out[...,2*count+1:3*count+1]-5.)
                attenuation=attenuation+dispersion*h.square()
        else:attenuation=torch.zeros_like(logits[...,:count])
        if kind=='fast':
            drift=.15*torch.tanh(out[...,-count:])*h
            c=cm(c,torch.stack((torch.cos(drift),torch.sin(drift)),-1))
        if kind=='moments':
            p=logits.softmax(-1)[...,:count]*torch.exp(-attenuation)
        else:
            s=torch.cat([logits[...,:count]-attenuation,logits[...,count:]],-1)
            p=s.softmax(-1)[...,:count]
        y=(c*p[...,None]).sum(-2)
        if details:return dict(pred=y,weights=p,attenuation=attenuation,cand=c,logits=logits)
        return y
