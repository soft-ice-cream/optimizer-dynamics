"""Secondary task: causal denoising of every real sample after a 512-sample prefix.
A separate readout diagnostic. No missing bands or group labels at inference.
"""
import torch
from resoss import pitch,unit,TAU,SEEDS,Gate
from fit import DEV,ridge
from evaluate import savecsv,ratio

N,T=512,128


def observations(m,seed):
    rng=torch.Generator(device=DEV).manual_seed(seed)
    f=torch.rand((2*m,1),device=DEV,generator=rng)*.06+.04
    time=torch.arange(N+T,device=DEV)
    walk=.04*torch.randn(2,2*m,N+T,device=DEV,generator=rng).cumsum(-1)
    walk[1,:m]=walk[0,:m]
    offset=TAU*torch.rand(2,2*m,1,device=DEV,generator=rng)
    y=(TAU*f*time+walk[0]+offset[0]).cos()+(2*(TAU*f*time+walk[1])+offset[1]).cos()
    return y+torch.randn(y.shape,device=DEV,generator=rng),y[:,N:]


def filt(x,decay):
    # Truncated at the start of each record, linear (noncircular) convolution.
    t=torch.arange(x.shape[-1],device=x.device)
    h=torch.exp(-decay*t)
    return torch.fft.ifft(torch.fft.fft(x,n=2048)*torch.fft.fft(h,n=2048))[:,:x.shape[1]]


def split(x,y,variant='all'):
    f=pitch(x[:,:N])[:,None]
    t=torch.arange(x.shape[1],device=x.device)
    rot=torch.exp(1j*TAU*f*t)
    z=[]
    for a,w in zip((.032,.052),(rot,rot.square())):
        z.append(2*(1-torch.exp(x.new_tensor(-a)))*filt(x*w.conj(),a)*w)
    a,b=z
    q=unit(a).square()*unit(b).conj()
    weight=a.abs()*b.abs()
    weight=weight/(.25+weight)
    def memory(half):
        term=torch.cat([weight*q,weight.to(q.dtype)],0)
        s,n=filt(term,torch.cat([f,f])*0.69314718/half).chunk(2)
        return (s/(n.real.clamp_min(0)+.001))[:,N-1:-1]
    short,long=memory(2.),memory(16.)
    a,b=a[:,N:],b[:,N:]
    q=q[:,N:]
    feat=torch.stack([a.real,a.imag,b.real,b.imag],-1)
    i,j=torch.triu_indices(4,4,device=x.device)
    base=torch.cat([x[:,N:,None],feat,torch.view_as_real(unit(a)),torch.view_as_real(unit(b))],-1)
    u=unit(a).conj()*b
    v=unit(a)*a
    raw=torch.stack([u.real,u.imag,v.real,v.imag],-1)
    def orient(m):
        return torch.cat([torch.view_as_real(u*m),torch.view_as_real(v*m.conj())],-1)
    z0={'target':y,'off':base,
        'poly':torch.cat([base,feat[:,:,i]*feat[:,:,j]],-1),
        'original':torch.cat([base,raw],-1),
        'instant':torch.cat([base,raw,orient(q)],-1),
        'candidate':torch.cat([base,orient(long),orient(short),orient(unit(long))],-1),
        'score':long.abs(),
        'gate':torch.stack([a.abs(),b.abs(),long.abs(),short.abs(),
                        (long-short).abs(),(long-q).abs(),(short-q).abs(),
                        (long*q.conj()).real,(short*q.conj()).real],-1)}
    return {k:tval.contiguous() for k,tval in z0.items()}


def make(m,seed):
    data=[]
    for j in range(0,m,256):
        data.append(split(*observations(min(m-j,256),seed*100+j//256)))
    return {k:torch.cat([torch.cat([r[k].chunk(2)[g] for r in data]) for g in (0,1)]) for k in data[0]}


def train_coef(d):
    result={}
    for key in ['off','poly','original','instant','candidate']:
        end=len(d[key])//2 if key=='candidate' else len(d[key])
        x=d[key][:end].flatten(0,1)
        y=d['target'][:end].flatten()
        result[key]=ridge(x,y).real.contiguous()
    return result


def outputs(d,co):
    p={k:d[k]@v for k,v in co.items()}
    r=p['candidate']-p['off']
    netx=torch.cat([d['gate'],r.abs().unsqueeze(-1)],-1)
    return p,r,netx


def gates(d,co):
    p,r,x=outputs(d,co)
    a=(d['target']-p['off'])*r
    c=r.square()
    a[len(a)//2:]*=2
    c[len(c)//2:]*=2
    a,c,x=a.flatten(),c.flatten(),x.flatten(0,1)
    edge=torch.quantile(d['score'],torch.arange(1,6,device=DEV)/6.)
    matrix=(torch.bucketize(d['score'].flatten(),edge)[:,None]==torch.arange(6,device=DEV)).float()
    weights=((matrix.T@a)/(matrix.T@c+1.e-7)).clamp(0.,1.)
    net=Gate(x.shape[-1],16).to(DEV)
    net.center.copy_(x.mean(0))
    net.spread.copy_(x.std(0).clamp_min(.01))
    opt=torch.optim.AdamW(net.parameters(),lr=.008)
    for _ in range(450):
        i=torch.randint(len(a),(2048,),device=DEV)
        g=net(x[i])
        loss=(c[i]*g.square()-2*a[i]*g).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval(),edge,weights


@torch.no_grad()
def errors(d,co,models):
    p,r,x=outputs(d,co)
    net,edges,weights=models
    p["six"]=p["off"]+r*weights[torch.bucketize(d['score'],edges)]
    p["risk"]=p["off"]+r*net(x)
    return {k:(v-d["target"]).square().mean(1).cpu().double() for k,v in p.items()}


if __name__=='__main__':
    test=make(2048,41003)
    runs=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        co=train_coef(make(1024,20000+seed))
        net=gates(make(1024,30000+seed),co)
        runs.append(errors(test,co,net))
    agg={k:torch.stack([d[k] for d in runs]) for k in runs[0]}
    rows=[]
    for key,r in agg.items():
        a,b=r.mean(0).chunk(2)
        rat,lo,hi=ratio([a,b],agg['six'].mean(0).chunk(2))
        row=dict(method=key,locked=a.mean().item(),independent=b.mean().item(),balanced=r.mean().item(),
                 sd=r.mean(1).std().item(),vs_six=rat,lo=lo,hi=hi,
                 **{f'seed_{s}':r[j].mean().item() for j,s in enumerate(SEEDS)})
        rows.append(row)
        print(key,round(row['balanced'],7),round(rat,6))
    savecsv('denoise.csv',rows)
    x,y=observations(16,98273)
    def forward(x):
        p,r,t=outputs(split(x,y),co)
        return p['off']+r*net[0](t)
    with torch.no_grad():
        p=forward(x)
        x[:,-64:]=200.
        u=forward(x)
        diff=(u[:,:64]-p[:,:64]).abs().max().item()
        print('Future perturbation delta (float32 FFT, inputs set to 200):',diff)
        assert diff<.0005
