"""Fit candidates, train gates on separate sequences and select strength on validation."""
import argparse
import json
from pathlib import Path
import time
import torch
from statistics import mean
from resoss import Gate,SEEDS,NETS,METHODS,BASELINES,inputs,predictors,controls
from signals import dataset

ROOT=Path(__file__).resolve().parent
DEV='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
BUDGETS=(.01,.05,.10)


def ridge(x,y):
    x,y=x.to(torch.complex128),y.to(torch.complex128)
    return torch.linalg.solve(x.mH@x+.001*len(x)*torch.eye(x.shape[1],device=x.device),x.mH@y).cfloat()


def candidates(data):
    y=data['target']
    half=len(y)//2
    coeff={name:ridge(data[name],y) for name in ['base','original','instant']}
    coeff['full']=ridge(data['full'][:half],y[:half])
    return coeff


def fit_gates(data,coeff,steps=480):
    # Minimize squared risk of fixed candidates, with extra mass on independent
    # and unannounced-break outcomes. A separate holdout calibrates strength.
    b,d=predictors(data,coeff)
    count=len(d)//2
    y=data['target']
    z=(y-b)*d.conj()
    a=z.real.clone()
    c=d.abs().square()
    a[count:]*=2
    c[count:]*=2
    a[:count]+=.3*((data['broken'][:count]-b[:count])*d[:count].conj()).real
    c[:count]*=1.3
    tables={}
    for name,k in [('fixed',1),('six',6)]:
        score=data['score']
        edges=(torch.quantile(score,torch.arange(1,k,device=score.device)/k)
               if k>1 else score.new_empty(0))
        idx=torch.bucketize(score,edges)
        m=(idx[:,None]==torch.arange(k,device=score.device)).float()
        vals=((m.T@a)/(m.T@c+1.e-8)).clamp(0.,1.)
        tables[name]=(edges,vals)
    nets={}
    x={}
    for name,width in zip(NETS,[32,8,22,16]):
        x[name]=inputs(data,b,d,name)
        model=Gate(x[name].shape[1],width).to(d.device)
        model.center.copy_(x[name].mean(0))
        model.spread.copy_(x[name].std(0).clamp_min(.01))
        nets[name]=model
    opt=torch.optim.AdamW([p for net in nets.values() for p in net.parameters()],lr=.013)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.001)
    for _ in range(steps):
        j=torch.randint(len(d),(1024,),device=d.device)
        loss=0.
        for name,net in nets.items():
            g=net(x[name][j])
            loss=loss+(c[j]*g.square()-2*a[j]*g).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    return {k:n.eval() for k,n in nets.items()},tables


def optimal(b,d,y):
    # Coefficients of MSE(b+s*d) = C + B*s + A*s^2.
    r=y-b
    return torch.stack([r.abs().square(),-2*(r*d.conj()).real,d.abs().square()],1).mean(0)


@torch.no_grad()
def calibrate(val,coeff,nets,table):
    b,d,g=controls(val,coeff,nets,table)
    y=val['target']
    m=len(y)//2
    scales={}
    for name,a in g.items():
        v=a*d
        stats=torch.stack([optimal(b[:m],v[:m],y[:m]),optimal(b[m:],v[m:],y[m:]),
                           optimal(b[:m],v[:m],val['broken'][:m])]).cpu().double()
        grid=torch.linspace(0,1,401,dtype=torch.double)
        loss=stats@torch.stack([torch.ones_like(grid),grid,grid**2])
        scales[name]={}
        for budget in BUDGETS:
            ok=(loss[1]<=1.005*loss[1,0])&(loss[2]<=(1+.8*budget)*loss[2,0])
            ix=torch.where(ok,loss[0]+loss[1],float('inf')).argmin().item()
            if name=='always': ix=len(grid)-1
            scales[name][budget]={"scale":float(grid[ix]),"balanced":float(loss[:2,ix].mean()),
                                  "ind":float(loss[1,ix]/loss[1,0]),"break":float(loss[2,ix]/loss[2,0])}
    return scales


def restore(path,device=DEV):
    ck=torch.load(path,map_location=device,weights_only=True)
    nets={}
    for key,(shape,state) in ck['nets'].items():
        net=Gate(*shape).to(device)
        net.load_state_dict(state)
        nets[key]=net.eval()
    return ck['coef'],nets,ck['table'],ck['cal']


def train(seed,direction,out,m=4096,steps=480):
    torch.manual_seed(seed)
    start=time.perf_counter()
    make=lambda k: dataset(m,100*seed+10*direction+k,DEV,direction=direction)
    co=candidates(make(1))
    nets,table=fit_gates(make(2),co,steps)
    cal=calibrate(make(3),co,nets,table)
    packed={key:((net.body[0].in_features,net.body[0].out_features),net.state_dict()) for key,net in nets.items()}
    torch.save(dict(coef=co,nets=packed,table=table,cal=cal),out/f"all_{direction}_{seed}.pt")
    shape,state=packed['risk']
    torch.save(dict(direction=direction,shape=shape,network=state,scale=cal['risk'][.05]['scale'],
                    coef={k:co[k] for k in ['base','full']}),out/f"model_{direction}_{seed}.pt")
    print(f"band {direction} seed {seed} {time.perf_counter()-start:.1f}s",
          " ".join(f"{k}={v[.05]['balanced']:.4f}" for k,v in cal.items()),flush=True)
    return cal


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    out=ROOT/('smoke' if args.smoke else 'models')
    out.mkdir(exist_ok=True)
    print('Torch',str(torch.__version__),torch.cuda.get_device_name() if DEV=='cuda' else 'CPU')
    decisions={}
    for direction in [2,1]:
        configs=[train(s,direction,out,*((256,8) if args.smoke else ())) for s in (SEEDS[:1] if args.smoke else SEEDS)]
        scores={k:mean([a[k][.05]['balanced'] for a in configs]) for k in BASELINES}
        decisions[direction]={"winner":min(scores,key=scores.get),"scores":scores,"per_seed":configs}
        print('Selected',decisions[direction]['winner'])
        (out/'validation.json').write_text(json.dumps(decisions,indent=2,allow_nan=False),encoding='utf8')
