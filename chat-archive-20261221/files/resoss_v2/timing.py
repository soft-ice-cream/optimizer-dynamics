"""Measure the added cost of optional sweep estimation, excluding model loading."""
import json
import time
from statistics import median
import torch
from resoss import load_model,features,predictors,inputs
from evaluate import OUT,MODELS
from signals import sample
from sweep import estimate


@torch.no_grad()
def run():
    if not torch.cuda.is_available():
        print("Requires a CUDA GPU")
        return
    threshold=json.loads((OUT/'threshold.json').read_text())['threshold']
    ck,net=load_model(MODELS/'model_2_161.pt','cuda')
    x,h,*_=sample(256,10999,'cuda',direction=2,drift=.005)
    def call(use):
        f,v=estimate(x[:,:512],threshold) if use else (None,None)
        ft=features(x,h,512,2,known=f,sweep=v,controls=False)
        b,d=predictors(ft,ck['coef'])
        return b+ck['scale']*net(inputs(ft,b,d,'risk'))*d
    for _ in range(10):call(False)
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    for _ in range(10):call(True)
    torch.cuda.synchronize()
    cache=torch.cuda.memory_allocated()-base
    ms={'fixed':[],'sweep':[]}
    peak={}
    for i in range(9):
        for label in (list(ms) if i%2==0 else list(ms)[::-1]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            for _ in range(50):call(label=='sweep')
            torch.cuda.synchronize()
            ms[label].append((time.perf_counter()-t)*1000/50)
            peak[label]=torch.cuda.max_memory_allocated()-base-(cache if label=='fixed' else 0)
    res=dict(median_ms={k:median(v) for k,v in ms.items()},peak_extra=peak,cache=cache,ms=ms)
    print(res)
    (OUT/'sweep_cost.json').write_text(json.dumps(res,indent=2),encoding='utf-8')


if __name__=='__main__':run()
