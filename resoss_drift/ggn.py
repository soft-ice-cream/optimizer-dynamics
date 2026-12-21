import pilot as b, torch, math, time
from pool_resnet import data_split
torch.manual_seed(735904)
(X,Y),validation=data_split()
n=128
assert X.shape[0]==1920
net=b.model().cuda().to(memory_format=torch.channels_last).eval()
params=list(net.parameters())
d=sum(p.numel() for p in params)
inp=torch.empty_like(X[:n])
inp.copy_(X[:n])
probe=torch.randn(d,device="cuda")
probe/=probe.norm()
aux=torch.zeros((n,10),device='cuda',requires_grad=True)
def flat(arr):
    return torch.cat([a.reshape(-1) for a in arr])
def matvec():
    z=net(inp)
    jt=flat(torch.autograd.grad(z,params,aux,create_graph=True))
    u=torch.autograd.grad(jt,aux,probe)[0]
    p=z.detach().softmax(1)
    v=p*(u-(p*u).sum(1,keepdim=True))
    o=flat(torch.autograd.grad(z,params,v/n))
    return o,(u*v).sum()/n
def load(seed):
    state=torch.load(b.OUT/'confirm'/str(seed)/'root.pt',weights_only=True,map_location="cuda")
    with torch.no_grad():
        torch._foreach_copy_(params,list(state[:len(params)]))
    return float(params[0].norm().detach())
def full(q):
    probe.copy_(q)
    total=torch.zeros_like(q)
    dot=torch.zeros((),device="cuda",dtype=q.dtype)
    for x in X.split(n):
        inp.copy_(x)
        graph.replay()
        total.add_(fixed)
        dot.add_(ray)
    assert torch.isclose(total@q,dot,rtol=1e-4,atol=1.e-6)
    return total/(len(X)//n)
t=time.perf_counter()
load(1002)
s=torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(4): matvec()
torch.cuda.current_stream().wait_stream(s)
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    fixed,ray=matvec()
for seed in range(1002,1008):
    norm=load(seed)
    inp.copy_(X[:n])
    probe.normal_()
    probe.div_(probe.norm())
    plain=matvec()[0]
    graph.replay()
    err=((plain-fixed).norm()/plain.norm()).item()
    assert err<1e-4,err
    q=probe.double()
    q=q/q.norm()
    m=42
    Q=torch.empty((m,d),device='cuda',dtype=torch.float64)
    G=torch.empty_like(Q)
    for i in range(m):
        Q[i]=q
        r=full(q)
        G[i]=r
        for _ in range(2):
            r=r-(Q[:i+1]@r)@Q[:i+1]
        q=r/r.norm()
    A=Q@G.T
    vals,vec=torch.linalg.eigh((A+A.T)/2)
    vals=vals.flip(0)[:10]
    E=vec.flip(1)[:,:10].T
    res=((E@G)-vals[:,None]*(E@Q)).norm(dim=1)/vals
    print(seed,'eig',[round(float(a),4) for a in vals],'res_max',float(res.max()),'res1',float(res[0]),'asym',float((A-A.T).abs().max()),'check',err,'elapsed',round(time.perf_counter()-t,1),flush=True)

