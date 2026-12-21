"""Exploratory follow-up. Freeze the published first-round candidates.
Compare the same price grid in each gate family on entirely new records.
"""
import json
import torch
from resoss import Gate,inputs,predictors,controls,SEEDS
from fit import DEV,restore,optimal
from evaluate import MODELS,OUT,savecsv,summary
from signals import dataset

PRICES=(1.,2.,4.,8.,16.,32.,64.,128.)
CONTENDERS=['six','poly','risk']


def fit_menu(data,co,key,seed):
    torch.manual_seed(seed)
    b,d=predictors(data,co)
    n=len(b)//2
    a=((data['target']-b)*d.conj()).real
    c=d.abs().square()
    a[:n]+=.25*((data['broken'][:n]-b[:n])*d[:n].conj()).real
    c[:n]*=1.25
    if key=='six':
        score=data['score']
        edges=torch.quantile(score,torch.arange(1,6,device=DEV)/6.)
        ids=torch.bucketize(score,edges)
        m=(ids[:,None]==torch.arange(6,device=DEV)).float()
        values=[]
        for price in PRICES:
            w=torch.ones_like(a)
            w[n:]=price
            values.append(((m.T@(a*w))/(m.T@(c*w)+1.e-8)).clamp(0.,1.))
        return edges,torch.stack(values)
    x=inputs(data,b,d,key)
    size=16 if key=='risk' else 8
    # Independent output heads for different relative prices, shared trunk.
    net=Gate(x.size(1),size).to(DEV)
    net.body[-1]=torch.nn.Linear(size,len(PRICES)).to(DEV)
    net.center.copy_(x.mean(0))
    net.spread.copy_(x.std(0).clamp_min(.01))
    opt=torch.optim.AdamW(net.parameters(),lr=.014)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,900,eta_min=.0007)
    price=x.new_tensor(PRICES)
    for i in range(900):
        ix=torch.randint(len(x),(2048,),device=DEV)
        pred=net(x[ix])
        w=torch.where(ix[:,None]>=n,price,1.)/(1.+price).sqrt()
        loss=(w*(pred.square()*c[ix,None]-2*pred*a[ix,None])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    return net.eval()


@torch.no_grad()
def menu_pred(data,co,key,model):
    b,d=predictors(data,co)
    if key=='six':
        edges,vals=model
        g=vals[:,torch.bucketize(data['score'],edges)]
    else:
        g=model(inputs(data,b,d,key)).T
    return b,d,g


def select(data,co,key,model):
    b,d,gg=menu_pred(data,co,key,model)
    n=len(b)//2
    y=data['target']
    opts=[]
    for j,g in enumerate(gg):
        v=g*d
        moments=torch.stack([optimal(b[:n],v[:n],y[:n]),optimal(b[n:],v[n:],y[n:]),
                   optimal(b[:n],v[:n],data['broken'][:n])]).double().cpu()
        scales=torch.linspace(0,1,401,dtype=torch.double)
        loss=moments@torch.stack([torch.ones_like(scales),scales,scales**2])
        good=(loss[1]<=loss[1,0]*1.0025)&(loss[2]<=loss[2,0]*1.04)
        balanced=loss[:2].mean(0)
        i=torch.where(good,balanced,torch.inf).argmin()
        opts.append((float(balanced[i]),j,float(scales[i])))
    return min(opts)


def export(co,net,j,scale,direction,seed):
    # Keep only the chosen head. Compatible with resoss.load_model/predict.
    shape=(net.body[0].in_features,net.body[0].out_features)
    state={k:v.detach().clone() for k,v in net.state_dict().items()}
    for k in ('body.2.weight','body.2.bias'):
        state[k]=state[k][j:j+1].clone()
    torch.save(dict(coef={k:co[k] for k in ('base','full')},direction=direction,shape=shape,
                    network=state,scale=scale),MODELS/f"weighted_{direction}_{seed}.pt")


def run():
    decisions={}
    all_rows,seed_rows=[],[]
    for band in (2,1):
        trials=[]
        for seed in SEEDS:
            co,nets,tables,cal=restore(MODELS/f'all_{band}_{seed}.pt')
            train=dataset(8192,200000+seed*10+band,DEV,direction=band)
            val=dataset(12288,300000+seed*10+band,DEV,direction=band)
            menu={}
            for key in CONTENDERS:
                m=fit_menu(train,co,key,seed+band)
                score,j,scale=select(val,co,key,m)
                menu[key]=(m,j,scale,score)
                if key=='risk': export(co,m,j,scale,band,seed)
            print('validation',band,seed,[(key,PRICES[j],scale,round(score,5))
                for key,(_,j,scale,score) in menu.items()],flush=True)
            trials.append((co,nets,tables,cal,menu))
        means={k:sum(t[-1][k][-1] for t in trials)/len(trials) for k in CONTENDERS}
        winner=min(['six','poly'],key=means.get)
        decisions[band]=dict(validation=means,winner=winner)
        for name,kw in [('fresh',{}),('unlock4',dict(change=('unlock',4))),('drift',dict(drift=.005))]:
            n=16384 if name=='fresh' else 4096
            data=dataset(n,800121+band,DEV,direction=band,**kw)
            losses,gs=[],[]
            with torch.no_grad():
                for seed,(co,nets,tables,cal,menu) in zip(SEEDS,trials):
                    b,d,g=controls(data,co,nets,tables,['off','risk','six','poly'])
                    gate={k+'_v1' if k!='off' else 'off':a*cal[k][.05]['scale'] for k,a in g.items()}
                    for key,(m,j,scale,score) in menu.items():
                        gate[key]=scale*menu_pred(data,co,key,m)[2][j]
                    def err(y):
                        loss=(y-data['target']).abs().square()
                        return torch.stack([loss[:n],loss[n:],(y[:n]-data['broken'][:n]).abs().square()])
                    ls={k:err(b+v*d) for k,v in gate.items()}
                    losses.append(ls)
                    gs.append(gate)
                    if name=='fresh':
                        for key,(m,j,scale,score) in menu.items():
                            seed_rows.append(dict(band=band,seed=seed,method=key,price=PRICES[j],scale=scale,
                                val=score,balanced=ls[key][:2].mean().item(),winner=winner,
                                ratio=(ls[key][:2].mean()/ls[winner][:2].mean()).item()))
            rows=summary(losses,gs,winner,band,name)
            if name=='fresh':
                for r in rows:
                    print(band,winner,r['method'],*[round(r[k],5) for k in
                        ['balanced','vs_winner','ind_ratio_hi','break_ratio']],flush=True)
            all_rows.extend(rows)
    savecsv('weighted.csv',all_rows)
    savecsv('weighted_seeds.csv',seed_rows)
    (OUT/'selection.json').write_text(json.dumps(decisions,indent=2),encoding='utf8')


if __name__=='__main__': run()
