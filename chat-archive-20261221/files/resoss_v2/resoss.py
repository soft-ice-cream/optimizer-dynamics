"""A one-pair causal ResOSS prototype for intermittent partial-band gaps.
Upper (direction=2) or lower (direction=1) harmonic is missing in the final gap.
The public model consumes noisy real waveforms, gap lengths and prefix length.
"""
import math
import torch
from torch import nn

TAU = 2*math.pi
STRIDE = 16
GAPS = (16,64,128)
SEEDS = (161,271,389,491,593)
BASELINES = ("off","fixed","six","last","poly")
NETS = ("last","poly","slow","risk")
METHODS = ("off","always","fixed","six","ar","hmm","last","poly","slow","risk")


def unit(x):
    return x / x.abs().clamp_min(1.e-6)


def pitch(x):
    # Harmonic-sum periodogram of the *prefix only*. No clean labels.
    nfft = 4096
    power = torch.fft.rfft(x, n=nfft).abs().square()
    idx = torch.arange(120, 500, device=x.device)
    peak = (power[:,idx]+power[:,2*idx]).argmax(1)
    return idx[peak].float()/nfft


def modal(x, h, n, direction=2, known=None, gamma=(.032,.052), sweep=None):
    """Exact zero-initialized diagonal poles sampled at every 16th prefix
    endpoint. Only the available band updates during the gap. States are
    returned in a demodulated frame referenced to the last prefix point.
    """
    assert n%STRIDE == 0 and direction in (1,2)
    pre = x[:,:n]
    f = pitch(pre) if known is None else known
    freq = f[:,None]*x.new_tensor([[1.,2.]])
    k = torch.arange(1-n,1,device=x.device,dtype=x.dtype)
    g = (gamma if isinstance(gamma,torch.Tensor) else x.new_tensor(gamma)).view(1,1,2)
    # Continuous exponentials in a rotating frame. Within-block exponential
    # weights followed by an exact, lower-triangular block convolution.
    cycles=k[None,:,None]*freq[:,None,:]
    if sweep is not None:
        cycles=cycles+(sweep[:,None,None]/(2*n))*k[None,:,None].square()*x.new_tensor([1.,2.])
    inp = pre[:,:,None] * torch.exp((-1j*TAU)*cycles)
    a = torch.arange(1-STRIDE,1,device=x.device,dtype=x.dtype)
    local = (inp.reshape(len(x),-1,STRIDE,2) * (g*a[:,None]).exp()).sum(2)
    local = local * (-2*torch.expm1(-g))
    steps = torch.arange(n//STRIDE,device=x.device)
    lag = steps[:,None]-steps[None,:]
    kernel = (-STRIDE*g*lag.clamp_min(0)[:,:,None]).exp()*(lag>=0)[:,:,None]
    z = torch.einsum('btj,ktj->bkj',local,kernel.to(local.dtype))
    # Always ignore samples beyond each example's requested endpoint.
    band = 2-direction
    times = torch.arange(1,x.shape[1]-n+1,device=x.device)
    mask = times[None,:] <= h[:,None]
    u = torch.where(mask,x[:,n:],0.)
    gv = g[0,0,band]
    vis=freq[:,band,None]*times[None,:]
    if sweep is not None:
        vis=vis+(3-direction)*sweep[:,None]*times[None,:].square()/(2*n)
    w = torch.exp(-gv*(h[:,None]-times[None,:]).clamp_min(0)-1j*TAU*vis)
    now = z[:,-1,band]*(-gv*h).exp()-2*torch.expm1(-gv)*(w*u).sum(1)
    rot = torch.exp(1j*TAU*direction*f*h)
    if sweep is not None:
        rot=torch.exp(1j*TAU*direction*(f*h+sweep*h.square()/(2*n)))
    return z, now, rot, f


def mean_decay(v, f, half, w):
    age = torch.arange(v.shape[1]-1,-1,-1,device=f.device)*STRIDE
    weights = w * torch.exp2(-age[None,:]*f[:,None]/half)
    return (weights*v).sum(1)/weights.sum(1).clamp_min(1.e-6)


def features(x,h,n,direction=2,known=None,gamma=(.032,.052),shuffle=False,
             neural=True, controls=True, sweep=None):
    z,now,rot,f = modal(x,h,n,direction,known,gamma,sweep)
    a,b = z.unbind(-1)
    q = unit(a).square()*unit(b).conj()
    weight = (a.abs().square()/(a.abs().square()+.18))*(b.abs().square()/(b.abs().square()+.18))
    if shuffle:
        q,weight = q.roll(1,0),weight.roll(1,0)
    fast = mean_decay(q,f,2.,weight)
    slow = mean_decay(q,f,16.,weight)
    avg = q.mean(1)
    last = q[:,-1]
    # Last missing-band observation, last still visible band, block dynamics.
    hist = z[:,:,direction-1]
    tail = hist[:,-1]
    c = unit(now)
    gap = h.float()/128
    # All complex candidate columns are rotated back to physical time.
    base = torch.stack([tail,unit(tail),hist[:,-2],hist[:,-3],hist[:,-4:].mean(1),
                        gap*tail,gap*unit(tail),gap.square()*unit(tail)],1)*rot[:,None]
    # For the inverse mapping using conjugate(z1) alone would double phase
    # innovation. Keep a reference sign from the last visible z1.
    if direction==2:
        transport = lambda m: c.square()*m.conj()
        old = c.square()
    else:
        transport = lambda m: c*unit(tail).conj()*m
        old = c*unit(tail).conj()
    align = torch.stack([transport(m) for m in
              [slow,unit(slow),fast,unit(fast),avg,last,gap*unit(slow),gap*unit(fast)]],1)*rot[:,None]
    res = {"base":base,"full":torch.cat([base,align],1),"score":avg.abs(),
           "pitch":f, "gap":gap}
    if controls:
        # Additional old-style single-interaction readouts, all given identical
        # history states and an extrapolated missing-band state.
        bi = a[:,-1].square()*b[:,-1].conj()/(1.e-6+a[:,-1].abs().square()+b[:,-1].abs().square()).pow(1.5)
        r = old*rot
        res["original"]=torch.cat([base,r[:,None],(r*now.abs())[:,None]],1)
        res["instant"]=torch.cat([res["original"],(r*bi.real)[:,None],(r*bi.imag)[:,None]],1)
        # Approximate observed phase autocorrelation and a two-state forward
        # filter with fixed hazard and noisy circular observation likelihoods.
        corr = q[:,1:]*q[:,:-1].conj()
        k = corr.mean(1)
        res["ar"]=k.abs().clamp(0,1).pow(h/STRIDE)
        p=torch.full_like(gap,.5)
        for obs in corr.real.unbind(1):
            prior=.025+.95*p
            p=torch.sigmoid(torch.logit(prior)+1.7*obs-.85)
        res["hmm"]=p
    if not neural:
        return res
    local = [gap,tail.abs(),now.abs(),a[:,-1].abs(),b[:,-1].abs(),last.real,last.imag]
    history = [avg.abs(),weight.mean(1),slow.abs(),slow.real,slow.imag]
    lag = (q[:,2:]*q[:,:-2].conj()).mean(1)
    extra = [fast.abs(),(fast-slow).abs(),(last-slow).abs(),lag.real,lag.imag,
             (fast*slow.conj()).real,(last*fast.conj()).real]
    for name,vals in [('last',local),('slow',local+history),('risk',local+history+extra)]:
        res[name]=torch.stack(vals,1)
    if controls:
        # Give the generic quadratic gate ALL the features of the risk gate,
        # plus the pooled raw coordinates, their second moments and a lag.
        v=torch.view_as_real(z).flatten(2)
        i,j=torch.triu_indices(4,4,device=x.device)
        poly=torch.cat([v.mean(1),(v[:,:,i]*v[:,:,j]).mean(1),
                       (v[:,1:]*v[:,:-1]).mean(1),v[:,-1]],1)
        res["poly"]=torch.cat([res["risk"],poly],1)
    return res


class Gate(nn.Module):
    def __init__(self,dim,hidden):
        super().__init__()
        self.register_buffer('center',torch.zeros(dim))
        self.register_buffer('spread',torch.ones(dim))
        self.body=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,1))

    def forward(self,x):
        return torch.sigmoid(self.body((x-self.center)/self.spread)).squeeze(-1)


def predictors(feat,coef):
    base=feat['base']@coef['base']
    return base,feat['full']@coef['full']-base


def inputs(feat,b,d,name):
    return torch.cat((feat[name],torch.stack([b.abs(),d.abs(),(b*d.conj()).real],1)),1)


def controls(feat,coef,nets,table,methods=METHODS):
    b,d=predictors(feat,coef)
    g={}
    for m in methods:
        if m=='off': g[m]=torch.zeros_like(b.real)
        elif m=='always': g[m]=torch.ones_like(b.real)
        elif m in ('fixed','six'):
            edges,vals=table[m]
            g[m]=vals[torch.bucketize(feat['score'],edges)]
        elif m in NETS: g[m]=nets[m](inputs(feat,b,d,m))
        else: g[m]=feat[m]
    return b,d,g


def load_model(path, device='cpu'):
    ck=torch.load(path, map_location=device, weights_only=True)
    dim,hidden=ck['shape']
    net=Gate(dim,hidden).to(device)
    net.load_state_dict(ck['network'])
    return ck,net.eval()


@torch.no_grad()
def predict(model,wave,h,n):
    """Predict the missing unit phasor, returning its estimate and a [0,1] gate.
    wave is real [B, n+max_gap], h is a vector of positive integer gap sizes.
    Values in wave after n+h are padding and do not affect the result.
    """
    ck,net=model
    if wave.ndim!=2 or n<64 or n%STRIDE or h.shape!=(len(wave),):
        raise ValueError('Expected wave [B,L], prefix n>=64 divisible by 16, gaps [B].')
    if h.dtype not in (torch.int32,torch.int64) or h.min()<1 or h.max()>wave.shape[1]-n or n>4096:
        raise ValueError('Use integer gaps within wave and at most 4096 prefix samples.')
    ft=features(wave,h,n,ck['direction'],controls=False)
    b,d=predictors(ft,ck['coef'])
    gate=ck['scale']*net(inputs(ft,b,d,'risk'))
    return b+gate*d,gate
