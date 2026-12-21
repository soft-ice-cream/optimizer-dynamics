"""Fit one small net per seed and direction, with and without filter statistics."""
import torch
from torch import nn
import numpy as np
import json
from data import WORK,OUT
torch.set_num_threads(2)
SEEDS=[161,271,389,491,593]

def read(band,split):
    with np.load(WORK/f'expert_{band}_{split}.npz') as f: return dict(f)

def fit(train,val,test,key,seed,width=24):
    torch.manual_seed(seed)
    t=lambda a:torch.tensor(a,dtype=torch.complex64 if np.iscomplexobj(a) else torch.float)
    data=[(t(d[key]),t(d['P']),t(d['y'])) for d in (train,val,test)]
    X,P,y=data[0]
    mu=X.mean(0)
    sd=X.std(0).clamp(min=.05)
    model=nn.Sequential(nn.Linear(X.shape[1],width),nn.SiLU(),nn.Linear(width,13))
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    def predict(x,p): return (model((x-mu)/sd).softmax(1)[:,:12]*p).sum(1)
    best=float('inf')
    for epoch in range(32):
        for idx in torch.randperm(len(X)).split(256):
            loss=(predict(X[idx],P[idx])-y[idx]).abs().square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z=predict(*data[1][:2])
            err=(z-data[1][2]).abs().square().mean().item()
            if err<best:
                best=err
                ck={k:v.clone() for k,v in model.state_dict().items()}
                ep=epoch+1
    model.load_state_dict(ck)
    with torch.no_grad():
        result=[predict(*d[:2]).numpy() for d in data[1:]]
    return result,dict(mu=mu,sd=sd,model=ck,epoch=ep)

def calibrate(d,p):
    b=d['B']
    v=p-b
    linked=d['linked']
    def risk(y,mask):
        e=(b-y)[mask]
        dv=v[mask]
        return np.array([np.mean(abs(e)**2),2*np.mean((e*dv.conj()).real),np.mean(abs(dv)**2)])
    a=np.linspace(0.,1.,1001)
    p0,p1,p2=np.vstack([risk(d['y'],linked),risk(d['y'],~linked),risk(d['broken'],linked)]).T
    L=p0[:,None]+p1[:,None]*a+p2[:,None]*a*a
    allowed=(L[1]<=1.005*L[1,0])&(L[2]<=1.04*L[2,0])
    return float(a[np.argmin(np.where(allowed,L[0]+L[1],np.inf))])

def run(band):
    train,val,test=[read(band,s) for s in ('train','val','fresh')]
    result={'base':test['B'],'likelihood':test['M']}
    opt={'likelihood':calibrate(val,val['M'])}
    result['safe_likelihood']=test['B']+opt['likelihood']*(test['M']-test['B'])
    for key,name in [('X','small'),('Y','augmented')]:
        raw=[]
        safe=[]
        opt[name]=[]
        for seed in SEEDS:
            (pv,pt),ck=fit(train,val,test,key,seed)
            scale=calibrate(val,pv)
            raw.append(pt)
            safe.append(test['B']+scale*(pt-test['B']))
            opt[name].append(dict(seed=seed,scale=scale,epoch=ck['epoch']))
            torch.save(dict(**ck,scale=scale),OUT/f'gate_{band}_{key}_{seed}.pt')
        result[name]=np.stack(raw,1)
        result['safe_'+name]=np.stack(safe,1)
    (OUT/f'calibration_{band}.json').write_text(json.dumps(opt,indent=2))
    np.savez(WORK/f'gate_{band}.npz',**result)
    print('band',band,'scales',opt,flush=True)
    for k,z in result.items():
        linked=test['linked']
        loss=np.abs(z.T-test['y'])**2
        broken=np.abs(z.T-test['broken'])**2
        print(k,*(round(l.mean(),5) for l in (loss,loss[...,~linked],broken[...,linked])),flush=True)

if __name__=='__main__':
    for b in (1,2): run(b)
