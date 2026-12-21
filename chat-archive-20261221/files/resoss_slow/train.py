"""Fixed data partitions. No validation-population or external-dataset access in this file."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, json, time, csv, sys
from features import *
from audio_data import read,WORK,OUT,WEIGHTS
import torch
from torch import nn
from nets import Memory,NEURAL,BASE
torch.set_num_threads(3)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
SEEDS=[273,419,991,1357,2371]
def make(kind,width):
    if kind.startswith('joint'):
        from wrapped import Joint
        return Joint(kind,width)
    if kind.startswith('proj'):
        from projection import Projection
        return Projection(kind,width)
    return Memory(kind,width)
def names(kind):
    if kind in BASE:return ['h','v0','rfk']+(['raw','query'] if kind=='raw' else ['aligned','aligned_query'])
    f=['hist','time','evidence','h','v0','rfk','cand']
    if kind in ('hybrid','jointgru'):f+=['aligned']
    if kind in ('grublend','linblend','gruprior','linprior'):f+=['aligned','aligned_query']
    if kind.startswith('joint'):f+=['slope','intercept','future']
    if kind.startswith('proj'):f+=['mom_cand','xobs','aligned']
    return f
def mode(kind):
    if kind in ('noamp','jointphase','projphase'):return 'phase'
    if kind in ('misspec','jointwrong','projwrong'):return 'wrong'
    return 'full'
def get_features(ds,kind,hs=GRID,k=2):
    return encode(*input_arrays(ds,hs),gaps=hs,k=k,phase_only=mode(kind)=='phase',wrong=mode(kind)=='wrong')
def tensor(a,device=DEVICE):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)
def build(tag,key):
    ds=read(tag)
    features=get_features(ds,key)
    feat={k:tensor(v) for k,v in features.items()}
    return feat,tensor(target(ds)),tensor(weights(ds['ids'],ds['note']))
def param_count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
def apply(net,d,b=2048):
    out=[]
    for j in range(0,len(d['h']),b):
        out.append(net({k:v[j:j+b] for k,v in d.items()}))
    return torch.cat(out,0)
def fit(kind,seed,train,dev,width=64,epochs=60,lr=.003,batch=256,wd=.01,save=True,prefix=''):
    keys=names(kind)
    X,Y,W=train
    V,T,R=dev
    X={k:X[k] for k in keys}
    V={k:V[k] for k in keys}
    torch.manual_seed(seed)
    net=make(kind,width).to(DEVICE)
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=lr*.04)
    best=float('inf');rows=[];start=time.perf_counter()
    for ep in range(epochs):
        net.train()
        loss_acc=0
        for idx in torch.randperm(len(Y),device=DEVICE).split(batch):
            inp={k:v[idx] for k,v in X.items()}
            if hasattr(net,'objective'):per=net.objective(inp,Y[idx])
            else:
                preds=net(inp)
                per=(preds-Y[idx]).square().sum(-1).mean(-1)
            loss=(per*W[idx]).mean()
            loss_acc=loss_acc+loss.detach()*len(idx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        anneal.step()
        net.eval()
        with torch.no_grad():
            yhat=apply(net,V)
            per=(yhat-T).square().sum(-1).mean(-1)
            val=(R*per).mean().item()
            train_loss=(loss_acc/len(Y)).item()
        if not np.isfinite([val,train_loss]).all():raise FloatingPointError((kind,seed,ep))
        rows.append((ep+1,train_loss,val))
        if val<best:
            best,epoch=val,ep+1
            best_weights={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
            prediction=yhat.detach().cpu().numpy().copy()
    item=dict(kind=kind,seed=seed,width=width,lr=lr,wd=wd,batch=batch,epochs=epochs,
        best=epoch,train=rows[epoch-1][1],dev=best,params=param_count(net),
        secs=round(time.perf_counter()-start,3))
    print('%-15s %4d %3d %7d epoch %2d dev %.6f train %.6f %6.2fs'%(kind,seed,width,item['params'],epoch,best,item['train'],item['secs']),flush=True)
    if save:
        label=prefix+kind+'_'+str(seed)
        np.savez_compressed(WEIGHTS/f'{label}.npz',**best_weights)
        np.savez_compressed(OUT/f'{label}_dev.npz',pred=prediction,trace=np.asarray(rows))
        (WEIGHTS/f'{label}.json').write_text(json.dumps(item,indent=2))
    return item
def load(net_label,device='cpu'):
    info=json.loads((WEIGHTS/f'{net_label}.json').read_text())
    net=make(info['kind'],info['width'])
    with np.load(WEIGHTS/f'{net_label}.npz') as params:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in params.items()})
    return net.to(device).eval()
def run(args):
    print(DEVICE,torch.__version__,flush=True)
    if DEVICE=='cuda':print(torch.cuda.get_device_name(0),flush=True)
    stage='sample2' if args.smoke else 'fit2'
    val='sample2' if args.smoke else 'dev2'
    last=None
    for kind in args.kinds:
        if mode(kind)!=last:
            if last is not None:del tr,dev
            tr,dev=build(stage,kind),build(val,kind)
            print('data',len(tr[1]),len(dev[1]),flush=True)
            last=mode(kind)
        for sd in args.seeds:
            file=WEIGHTS/(args.prefix+kind+'_'+str(sd)+'.json')
            if args.resume and file.exists():continue
            fit(kind,sd,tr,dev,width=args.width,epochs=(2 if args.smoke else args.epochs),lr=args.lr,
                batch=args.batch,wd=args.wd,save=not args.smoke,prefix=args.prefix)
    if not args.smoke:
        (OUT/'hardware.json').write_text(json.dumps(dict(device=DEVICE,
            gpu=torch.cuda.get_device_name(0) if DEVICE=='cuda' else '',torch=torch.__version__,
            cuda=torch.version.cuda,numpy=np.__version__,python=sys.version),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kinds',nargs='+')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--prefix',default='')
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--wd',type=float,default=.01)
    run(p.parse_args())
