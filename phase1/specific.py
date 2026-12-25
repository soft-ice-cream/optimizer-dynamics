"""Exploratory study of image-specific response. Run python -Bm phase1.specific."""
import os
from pathlib import Path
import json
import torch
from torchvision.datasets import CIFAR10
import train as m
from . import response

def decompose(stack,z0,y):
    q=stack.double()-stack.double().mean(dim=0,keepdim=True)
    shared=q.mean(1,keepdim=True)
    individual=q-shared
    total=q.square().mean().item()
    common=shared.square().mean().item()
    specific=individual.square().mean().item()
    assert abs(total-specific-common)<1e-12
    return dict(common=common,specific=specific,base_ce=torch.nn.functional.cross_entropy(z0,y).item())

if __name__=='__main__':
    torch.set_num_threads(min(os.cpu_count() or 2,4))
    torch.use_deterministic_algorithms(True)
    m.DEVICE='cpu'
    os.environ.setdefault('CIFAR_HOME','./data')
    CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
    batch,_,_=m.data()
    # Reuse the entire paired response protocol. Only replace its summary callback.
    response.loss_split=decompose
    out={s:response.experiment(s,batch) for s in (6301,6302,6303)}
    Path('specific.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
