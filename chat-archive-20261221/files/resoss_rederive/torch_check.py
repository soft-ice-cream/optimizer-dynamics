import torch as T
import numpy as np, json, sys
def torch_check(path):
    import torch as T
    from torch import nn
    T.set_num_threads(1)
    with np.load(path) as r:
        W={k[2:]:r[k] for k in r.files if k.startswith('w_')}
        d,g,G,aligned,time=[r[k] for k in ('d','g','gram','aligned','time')]
    n=len(d)
    f={'aligned':aligned,'time':time}
    return gradient_check(W,d,g,G,n,f,T,nn)
def gradient_check(W,d,g,G,n,f,T,nn):
    gru=nn.GRU(15,32,batch_first=True).double()
    head=nn.Sequential(nn.Linear(35,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4)).double()
    for net,prefix in [(gru,'encoder.'),(head,'head.body.')]:
        net.load_state_dict({k[len(prefix):]:T.from_numpy(v) for k,v in W.items() if k.startswith(prefix)})
    params=list(gru.parameters())+list(head.parameters())
    h=gru(T.from_numpy(f['aligned']).double())[1][-1]
    u=T.cat((h[:,None].expand(-1,4,-1),T.from_numpy(f['time']).double()),-1)
    q=head(u).reshape(n,4,2,2)
    d1,g1=T.view_as_complex(q/T.sqrt(1.+q.square().sum(-1,keepdim=True))).unbind(-1)
    err={'d':float(abs(d1.detach().numpy()-d).max()),'g':float(abs(g1.detach().numpy()-g).max())}
    checks=[]
    for i in (0,16,18):
        v=[]
        for A,B,C in T.view_as_complex(T.eye(24,dtype=T.float64).reshape(24,4,3,2)).transpose(1,2):
            t=2*(d1[i].conj()*(g1[i]*A-B)-g1[i].conj()*C).real.mean()
            v.append(T.cat([e.flatten() for e in T.autograd.grad(t,params,retain_graph=True)]))
        J=T.stack(v).detach()
        checks.append(float(abs(T.from_numpy(G[i])-J@J.T).max()))
    err['gram']=max(checks)
    return err
if __name__=="__main__":print(json.dumps(torch_check(sys.argv[1])))
