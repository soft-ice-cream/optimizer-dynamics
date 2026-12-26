"""On real ViT prefixes, test whether a small force subspace is closed under the tangent stiffness."""
import os
import argparse
import json
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchvision.datasets import CIFAR10
import train as model
from phase1.run import groups, B, N, lr
from phase1.cpu import step
from phase2.gate import B1, B2, EPS, grads

K = 4


def basis(X):
    # Reorthogonalized Gram-Schmidt. Rows are input directions, never Hessian fits.
    out = []
    for vec in X:
        v = vec.clone()
        for _ in range(2):
            for z in out:
                v -= (v @ z)*z
        assert v.norm() > 1.e-6*vec.norm()
        out.append(v/v.norm())
    return torch.stack(out)


def readout(seed, name, batch):
    torch.manual_seed(seed)
    net = model.ViT()
    opt = torch.optim.AdamW(groups(net), lr=.001, betas=(B1,B2), foreach=False)
    gen = torch.Generator().manual_seed(10000+seed)
    order = torch.randperm(N,generator=gen)
    for n, t in enumerate(order[:32*B].split(B)):
        step(net,opt,batch(t,gen),lr(n,name*3))
    obs = batch(order[32*B:33*B],gen)
    ps = list(net.parameters())
    raw, _ = grads(net,obs,{})
    t = 33
    # If the second-moment trajectory is externally prescribed, S is the
    # nominal bias-corrected step matrix multiplying an increment of m_hat.
    v = [(B2*opt.state[par]['exp_avg_sq']+(1-B2)*g.square())/(1-B2**t)
         for par,g in zip(ps,raw,strict=True)]
    A = torch.cat([(lr(t-1,'WWW')/(z.sqrt()+EPS)).flatten() for z in v]).double()
    nu = (1-B1)/(1-B1**t)
    D = A.sqrt()
    ids = order[33*B:(33+2*K)*B].split(B)
    pulses = []
    for i in range(K):
        x,_ = grads(net,batch(ids[2*i],gen),{})
        y,_ = grads(net,batch(ids[2*i+1],gen),{})
        pulses.append(torch.cat([(a-b).flatten() for a,b in zip(x,y,strict=True)]).double()*D)
    Q = basis(pulses)
    assert torch.max(abs(Q@Q.T-torch.eye(K))) < 1.e-9
    lengths = [p.numel() for p in ps]
    vectors = {i:[z.reshape_as(p) for p,z in zip(ps,(D*q).float().split(lengths),strict=True)]
               for i,q in enumerate(Q)}
    grad, mat = grads(net,obs,vectors)
    assert all(torch.equal(a,b) or torch.allclose(a,b,rtol=5e-4,atol=1.e-6)
               for a,b in zip(raw,grad,strict=True))
    Y = torch.stack([D*torch.cat([h.flatten() for h in mat[i]]).double() for i in range(K)])
    projected = Q @ Y.T
    skew = float((projected-projected.T).norm()/projected.norm())
    assert skew < 2.e-3
    projection = .5*(projected+projected.T)
    eig,U = torch.linalg.eigh(projection)
    Ymodal = U.T @ Y
    off = Ymodal-(Ymodal @ Q.T) @ Q
    rel = off.norm(dim=1)/Ymodal.norm(dim=1)
    gain = pulses[0].norm().item()
    print(seed,name,"eigenvalues",eig.tolist(),"out-of-span ratio",rel.tolist(),flush=True)
    return dict(projected=projected.tolist(),gram=(Y@Y.T).tolist(),nu=nu,
                skew=skew,eigenvalues=eig.tolist(),leakage=rel.tolist(),
                total=float(off.norm()/Y.norm()),first_norm=gain)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True,choices=(6601,6602))
    args=p.parse_args()
    torch.set_num_threads(min(os.cpu_count() or 2,4))
    torch.use_deterministic_algorithms(True)
    model.DEVICE='cpu'
    os.environ.setdefault('CIFAR_HOME','./data')
    CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
    batch,_,_=model.data()
    with sdpa_kernel(SDPBackend.MATH):
        result={k:readout(args.seed,k,batch) for k in 'WP'}
    obj=dict(seed=args.seed,results=result)
    Path(f'ritz-{args.seed}.json').write_text(json.dumps(obj,allow_nan=False)+'\n',encoding='utf8')


if __name__ == "__main__":
    main()
