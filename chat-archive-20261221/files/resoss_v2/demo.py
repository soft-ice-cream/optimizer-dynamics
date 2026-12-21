"""Smoke-test exported models on CPU. Can be run without any GPU or fitting."""
from pathlib import Path
import json
import torch
from resoss import predict,load_model
from signals import sample
from sweep import adaptive_predict

BASE=Path(__file__).resolve().parent


@torch.no_grad()
def example(band):
    threshold=json.loads((BASE/'results'/'threshold.json').read_text())['threshold']
    model=load_model(BASE/'models'/f'model_{band}_161.pt')
    # Synthetic data. Neither labels nor true carrier frequencies enter predict().
    x,h,target,_,_=sample(128,812,'cpu',direction=band,locked=True,drift=.005)
    p,g=predict(model,x,h,512)
    q,w=adaptive_predict(model,x,h,512,threshold)
    x2=x.clone()
    x2[torch.arange(x.shape[1])[None,:]>=512+h[:,None]]=12345.
    q2,w2=adaptive_predict(model,x2,h,512,threshold)
    assert (q2-q).abs().max()<1.e-5 and (w2-w).abs().max()<1.e-5
    print(f"Band {band}, synthetic drift examples, 128 inputs, locked phases")
    print("Fixed and adaptive MSE:",(p-target).abs().square().mean().item(),
          (q-target).abs().square().mean().item())
    print("First estimate and weight:",q[0].item(),w[0].item())


if __name__=='__main__':
    for band in [2,1]:example(band)
