"""Check late-step CUDA graph LR use against standalone standard CPU-controlled updates."""
import torch
import train
from pathlib import Path
import json
from run import lr

def run(is_radam):
    def opt(x,lr,graph):
        cls=torch.optim.RAdam if is_radam else torch.optim.AdamW
        kw=dict(foreach=graph,decoupled_weight_decay=True) if is_radam else dict(fused=True)
        return cls([x],lr=lr,weight_decay=.05,betas=(.9,.999),capturable=graph,**kw)
    torch.manual_seed(800)
    p=torch.nn.Parameter(torch.randn(64,64,device='cuda')*.02)
    p.grad=torch.randn_like(p)
    rate=torch.tensor(.001,device='cuda')
    g=opt(p,rate,True)
    for _ in range(3):
        g.step()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        g.step()
    deltas=[]
    for n in (1,5,6,33,225,226,1200,3375,5850,6750):
        r=lr(n-1,'cold')
        rate.fill_(r)
        q=torch.nn.Parameter(p.detach().clone())
        q.grad=p.grad.clone()
        eager=opt(q,r,False)
        for o,x in [(g,p),(eager,q)]:
            if o is eager:
                o.state[x]['step']=torch.tensor(float(n-1),device='cpu' if is_radam else 'cuda')
                for k in ('exp_avg','exp_avg_sq'):
                    o.state[x][k]=g.state[p][k].clone()
            else:
                o.state[x]['step'].fill_(n-1)
        graph.replay()
        eager.step()
        delta=float((p-q).detach().abs().max())
        assert int(g.state[p]['step'])==n and delta<2.e-6,(n,r,delta)
        deltas.append([n,r,delta])
    return deltas

if __name__=='__main__':
    s=torch.cuda.Stream()
    with torch.cuda.stream(s):
        print(json.dumps({k:run(k=='radam') for k in ('adam','radam')}))
