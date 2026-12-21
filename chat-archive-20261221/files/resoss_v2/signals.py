"""Controlled random-offset waveforms and paired counterfactuals."""
import torch
from resoss import TAU,GAPS,features


def sample(count,seed,device,n=512,direction=2,locked=True,db=0.,interval=(.04,.10),
           gap=None,change=None,drift=0.,noise=.04):
    gen=torch.Generator(device=device).manual_seed(seed)
    def norm(*s):
        return torch.randn(*s,device=device,generator=gen)
    def rand(*s):
        return torch.rand(*s,device=device,generator=gen)
    f=interval[0]+rand(count)*(interval[1]-interval[0])
    h=torch.tensor(GAPS,device=device)[torch.randint(3,(count,),generator=gen,device=device)]
    if gap is not None: h.fill_(gap)
    length=n+max(GAPS)
    t=torch.arange(1-n,length-n+1,device=device)
    # In both directions band "v" remains visible. Band "m" is masked.
    phase=rand(2,count,1)*TAU
    inc,alt=norm(2,count,length)*noise
    carrier=TAU*(f[:,None]*t+drift*t.float().square()/(2*n))
    shared=inc.cumsum(1)
    pv=(3-direction)*(carrier+shared)+phase[0]
    link=torch.full((count,length),locked,device=device,dtype=torch.bool)
    if change is not None:
        # Example: change=('unlock',4) -> independent last 4 cycles of context.
        recently=t[None,:]>-torch.round(change[1]/f[:,None])
        link=recently if change[0]=='relock' else ~recently
    pm=direction*(carrier+torch.where(link,inc,alt).cumsum(1))+phase[1]
    x=pv.cos()+(t<=0)*pm.cos()+norm(count,length)*(10.**(-db/20))
    end=n+h-1
    rows=torch.arange(count,device=device)
    y=torch.exp(1j*pm[rows,end])
    # Change only the hidden target's increments over the gap.
    broken=pm[:,n-1]+direction*(carrier[rows,end]+alt[:,n:].cumsum(1)[rows,h-1])
    return x,h,y,torch.exp(1j*broken),f


@torch.no_grad()
def dataset(m,seed,device,n=512,direction=2,known=False,shuffle=False,**kw):
    outs=[]
    for locked in [True,False]:
        for start in range(0,m,512):
            x,h,y,br,f=sample(min(m-start,512),seed*10000+int(locked)*1000+start//512,
                              device,n,direction,locked,**kw)
            ft=features(x,h,n,direction,f if known else None,shuffle=shuffle)
            ft.update(target=y,broken=br,truth=f,h=h)
            outs.append(ft)
    return {k:torch.cat([r[k] for r in outs]) for k in outs[0]}
