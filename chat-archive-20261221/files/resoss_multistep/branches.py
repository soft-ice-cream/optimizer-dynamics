"""Matched nonlinear outcomes. No test data used in a decision rule."""
from pathlib import Path
import time,sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'resoss_training'))
from replay import torch,device,ten,grad,fwd,verify,np
OUT=P/'out'
N,H,B=128,32,32
def run(s,x,y,features,labels,verify_grad=False):
    with np.load(s)as z:
        t=ten(z['t']).repeat(2*N,1)
        v=ten(z['v']).repeat(2*N,1)
        u=ten(z['U'][:,0].copy())
        v[N:]-=(v[N:]@u)[:,None]*u
        eta,beta=float(z['eta']),float(z['beta'])
        idx=np.random.default_rng(int(z['seed'])).integers(len(x),size=(H,N,B))
        ind=torch.as_tensor(idx,device=device)
    if verify_grad:verify(t,x[ind[0]],y[ind[0]])
    results=[]
    for j in range(H):
        ids=ind[j].repeat(2,1)
        v=beta*v-eta*grad(t,x[ids],y[ids])
        t=t+v
        logits=fwd(t,features)[1]
        ce=-(torch.log_softmax(logits,-1)*labels).sum(-1)
        train=ce[:,:len(x)].mean(1)
        test=ce[:,len(x):].mean(1)
        acc=(logits[:,len(x):].argmax(-1)==labels[:,len(x):].argmax(-1)).sum(1)
        results.append(torch.stack((train,test,acc),-1))
    a=torch.stack(results).view(H,2,N,3).cpu().numpy()
    assert np.isfinite(a).all()and a[:,:,:,:2].min()>=0.
    np.savez(OUT/s.name.replace('s_','y_'),train=a[:,:,:,0],test=a[:,:,:,1],correct=a[:,:,:,2].astype(np.int16))
def main():
    with np.load(OUT/'digits.npz')as z:
        x,y,xt,yt=[ten(z[k])for k in ('x','y','xt','yt')]
    features=torch.cat((x,xt))[None].expand(2*N,-1,-1)
    labels=torch.cat((y,yt))[None].expand(2*N,-1,-1)
    tic=time.perf_counter()
    files=sorted(OUT.glob('s_*.npz'))
    assert len(files)==180
    print(torch.__version__,device,flush=True)
    for j,s in enumerate(files):
        run(s,x,y,features,labels,j==0)
        if (j+1)%15==0:print(j+1,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':main()
