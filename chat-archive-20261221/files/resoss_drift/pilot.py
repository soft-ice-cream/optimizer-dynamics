"""Paired CIFAR-10 subset experiment. No augmentation or BatchNorm. Run train then report."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv,sys,time,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
OUT=Path(__file__).resolve().parent/'out'
OUT.mkdir(exist_ok=True)
DIR=os.getenv('CIFAR_HOME',r'C:\xiaotudui\dataset')
B=64
N=1920
M=N//B
LR=(.003,.01,.03)
MODES=('rr','iid')
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.fp32_precision='ieee'
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.set_num_threads(1)
def conv(cin,cout,k=3,s=1):
    return nn.Conv2d(cin,cout,k,s,k//2,bias=False)
def norm(c):
    return nn.GroupNorm(8,c)
class Res(nn.Module):
    def __init__(self,i,o,s):
        super().__init__()
        self.layer=nn.Sequential(conv(i,o,3,s),norm(o),nn.ReLU(),conv(o,o),norm(o))
        self.skip=nn.Identity() if s==1 else nn.Sequential(conv(i,o,1,s),norm(o))
    def forward(self,x):
        return F.relu(self.layer(x)+self.skip(x))
def model():
    layers=[conv(3,16),norm(16),nn.ReLU()]
    i=16
    for j,c in enumerate((16,32,64,128)):
        layers.extend((Res(i,c,1 if j==0 else 2),Res(c,c,1)))
        i=c
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(128,10))

def make_train():
    raw=CIFAR10(DIR,train=True,download=False)
    rng=np.random.default_rng(545543)
    labels=np.array(raw.targets)
    ids=np.array([rng.permutation(np.flatnonzero(labels==c)) for c in range(10)])
    tr=ids[:,:192].reshape(-1)
    va=ids[:,192:392].reshape(-1)
    assert len(np.intersect1d(tr,va))==0 and len(tr)==N
    np.savez(OUT/'cifar_ids.npz',train=tr,val=va)
    x=torch.tensor(raw.data[tr],device='cuda',dtype=torch.float32)/255
    mu=x.mean((0,1,2));sd=x.std((0,1,2))
    def transform(x):
        x=torch.as_tensor(x,device='cuda').float()/255
        return ((x-mu)/sd).permute(0,3,1,2)
    def pair(data,labels):
        return (transform(data),torch.tensor(labels,device='cuda',dtype=torch.long))
    def test():
        d=CIFAR10(DIR,train=False,download=False)
        return pair(d.data,d.targets)
    return pair(raw.data[tr],labels[tr]),pair(raw.data[va],labels[va]),test

def plan(seed,epochs,mode):
    rng=np.random.default_rng(seed)
    if mode=='rr':
        ids=rng.permuted(np.tile(np.arange(N),(epochs,1)),axis=1)
        assert (np.sort(ids,axis=1)==np.arange(N)).all()
        arr=ids.reshape(-1,B)
    else:
        assert mode=='iid'
        arr=rng.integers(N,size=(epochs*M,B))
        todo=np.arange(len(arr))
        while len(todo):
            todo=todo[(np.diff(np.sort(arr[todo],axis=1),axis=1)==0).any(1)]
            arr[todo]=rng.integers(N,size=(len(todo),B))
        assert np.all(np.diff(np.sort(arr,axis=1),axis=1)>0)
    return torch.as_tensor(arr,device='cuda')
class Engine:
    def __init__(self,training):
        self.x,self.y=training
        self.net=model().cuda().to(memory_format=torch.channels_last)
        self.params=list(self.net.parameters())
        self.vel=[torch.zeros_like(p) for p in self.params]
        self.eta=torch.full((),-.01,device='cuda')
        self.ix=torch.arange(B,device='cuda')
        print('GPU',torch.cuda.get_device_name(), 'parameters',sum(p.numel()for p in self.params),flush=True)
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(5):self.step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.step()
        self.validate()
    def step(self):
        self.net.zero_grad(set_to_none=True)
        logits=self.net(self.x.index_select(0,self.ix).contiguous(memory_format=torch.channels_last))
        F.cross_entropy(logits,self.y[self.ix]).backward()
        with torch.no_grad():
            torch._foreach_mul_(self.vel,.9)
            torch._foreach_addcmul_(self.vel,[p.grad for p in self.params],[self.eta]*len(self.params))
            torch._foreach_add_(self.params,self.vel)
    @torch.no_grad()
    def reset(self,key):
        torch.manual_seed(809310+key)
        new=model()
        self.net.load_state_dict(new.state_dict())
        for v in self.vel:v.zero_()
    @torch.no_grad()
    def restore(self,s):
        for v,u in zip(self.params+self.vel,s):v.copy_(u)
    def snapshot(self):
        return [v.detach().clone()for v in self.params+self.vel]
    def train(self,ids,eta):
        self.eta.fill_(-eta)
        for i in ids.unbind():
            self.ix.copy_(i)
            self.graph.replay()
    def validate(self):
        self.reset(100)
        ids=plan(231,1,'rr')[:4]
        # Independent, ungraphed heavy-ball equations at two different rates.
        ref=model().cuda().to(memory_format=torch.channels_last)
        ref.load_state_dict(self.net.state_dict())
        vel=[torch.zeros_like(p)for p in ref.parameters()]
        errs=[]
        for i,lr in zip(ids,(.003,.01,.03,.01)):
            ref.load_state_dict(self.net.state_dict())
            for a,b in zip(vel,self.vel):a.copy_(b)
            ref.zero_grad(set_to_none=True)
            F.cross_entropy(ref(self.x.index_select(0,i).contiguous(memory_format=torch.channels_last)),self.y[i]).backward()
            with torch.no_grad():
                for p,v in zip(ref.parameters(),vel):
                    v.copy_(.9*v-lr*p.grad);p.add_(v)
            self.train(i[None],lr)
            errs.append(torch.stack([(a-b).abs().max()for a,b in zip(self.params+self.vel,list(ref.parameters())+vel)]).max().item())
        print('same-state GPU eager checks',errs,flush=True)
        assert max(errs)<1e-5 and any(float(t.norm())>0 for t in self.vel)
    @torch.no_grad()
    def scores(self,data):
        x,y=data
        # Norm layers have no running buffers or train/eval switch.
        z=torch.cat([self.net(a)for a in x.split(256)],0)
        return z.double().log_softmax(1).cpu().numpy()

def metrics(p,y):
    return -p[np.arange(len(y)),y].mean(),(p.argmax(-1)==y).mean()
def save(name,rows):
    with (OUT/f'{name}.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def main():
    t=time.perf_counter()
    train,val,load_test=make_train()
    eng=Engine(train)
    print('warmup and init',round(time.perf_counter()-t,1),flush=True)
    if sys.argv[1:] == ['bench']:
        eng.reset(104)
        for mode in MODES:
            ids=plan(3456,5,mode);torch.cuda.synchronize()
            t=time.perf_counter();eng.train(ids,.01);p=eng.scores(val)
            print(mode,round(time.perf_counter()-t,2),metrics(p,val[1].cpu().numpy()),
                  'peak',torch.cuda.max_memory_allocated()/1e6,flush=True)
        return
    for tune in (True,False):
        rows=[]
        data=val if tune else load_test()
        y=data[1].cpu().numpy()
        for r in (range(2)if tune else range(2,8)):
            eng.reset(r)
            eng.train(plan(9823000+r,6,'rr'),.01)
            ref=eng.snapshot()
            p0=eng.scores(data)
            print('prefix',r,metrics(p0,y),'time',round(time.perf_counter()-t,1),flush=True)
            rec={'prefix':p0.astype(np.float32),'y':y}
            for mode in MODES:
                for eta in (LR if tune else sorted({.01,best[mode]})):
                    preds=[]
                    for j in range(2 if tune else 4):
                        eng.restore(ref)
                        eng.train(plan(3934100+100*r+j,10,mode),eta)
                        p=eng.scores(data)
                        assert np.isfinite(p).all()
                        loss,acc=metrics(p,y)
                        rows.append(dict(r=r,j=j,mode=mode,eta=eta,loss=loss,acc=acc))
                        preds.append(p.astype(np.float32))
                    rec[f'{mode}_{eta}']=np.stack(preds)
                    print(r,mode,eta,round(np.mean([u['loss'] for u in rows[-len(preds):]]),5),
                          'time',round(time.perf_counter()-t,1),flush=True)
            np.savez(OUT/f'cifar_{r}.npz',**rec)
            save('cifar_val' if tune else 'cifar_test',rows)
        if tune:
            best={mode:min(LR,key=lambda eta:np.mean([z['loss']for z in rows
                  if z['eta']==eta and z['mode']==mode]))for mode in MODES}
            print('chosen',best,flush=True)
            (OUT/'cifar_choice.json').write_text(json.dumps(best))
    print('Finished in',round(time.perf_counter()-t,2),'s')
if __name__=='__main__':main()
