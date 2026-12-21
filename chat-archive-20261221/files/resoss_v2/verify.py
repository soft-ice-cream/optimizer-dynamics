"""Check numerical accuracy, causality, exported weights, latency and allocation."""
import time
import json
from statistics import median
import torch
from resoss import SEEDS,STRIDE,TAU,features,modal,predict,load_model,controls
from signals import sample
from evaluate import OUT,MODELS
from fit import DEV,restore


@torch.no_grad()
def direct(x,h,n,direction):
    x=x.double()
    f=torch.linspace(.041,.099,len(x),device=x.device,dtype=x.dtype)
    got,last,phase,_=modal(x,h,n,direction,known=f)
    w=TAU*f[:,None]*x.new_tensor([1.,2.])
    gamma=x.new_tensor([.032,.052])
    lam=torch.exp(-gamma+1j*w)
    B=-2*torch.expm1(-gamma)
    z=torch.zeros_like(lam)
    seq=[]
    actual=torch.zeros_like(last)
    for k,u in enumerate(x.unbind(1)):
        z=z*lam+u[:,None]*B
        # Rotate by the absolute frame used by the implementation.
        if (k+1)%STRIDE==0 and k<n:
            seq.append(z*torch.exp(-1j*w*(k+1-n)))
        actual=torch.where(k+1==h+n,z[:,2-direction],actual)
    err=(torch.stack(seq,1)-got).abs().max().item()
    err2=(last*torch.exp(1j*w[:,2-direction]*h)-actual).abs().max().item()
    assert max(err,err2)<1.e-9
    return dict(prefix=err,visible_end=err2)


@torch.no_grad()
def check(band):
    x,h,*_=sample(96,721,DEV,direction=band)
    res=direct(x.cpu(),h.cpu(),512,band)
    ext=torch.where(torch.arange(x.shape[1],device=DEV)[None,:]>=512+h[:,None],
                    50*torch.randn_like(x),x)
    ck=load_model(MODELS/f'model_{band}_161.pt',DEV)
    y,g=predict(ck,x,h,512)
    yy,gg=predict(ck,ext,h,512)
    res["future_delta"]=max((y-yy).abs().max().item(),(g-gg).abs().max().item())
    assert res["future_delta"]==0
    co,nets,tables,cal=restore(MODELS/f'all_{band}_161.pt')
    f=features(x,h,512,band)
    b,d,g2=controls(f,co,nets,tables,['risk'])
    res["export_delta"]=(y-(b+cal['risk'][.05]['scale']*g2['risk']*d)).abs().max().item()
    res["batch_cpu_delta"]=(predict(load_model(MODELS/f'model_{band}_161.pt'),x.cpu(),h.cpu(),512)[0]-y.cpu()).abs().max().item()
    assert res["export_delta"]<1.e-5
    res['gate_params']={k:sum(p.numel() for p in m.parameters()) for k,m in nets.items()}
    for s in SEEDS:
        for kind in ['model','weighted']:
            path=MODELS/f'{kind}_{band}_{s}.pt'
            if not path.exists() and kind=='weighted':continue
            obj=load_model(path,DEV)
            pred,gate=predict(obj,x,h,512)
            assert pred.isfinite().all() and ((gate>=0)&(gate<=1)).all()
    return res


@torch.no_grad()
def bench():
    if DEV!='cuda':return {}
    co,nets,table,cal=restore(MODELS/'all_2_161.pt')
    x,h,*_=sample(256,930,DEV)
    def call(name):
        ft=features(x,h,512,2,neural=name=='risk',controls=False)
        b,d,g=controls(ft,co,nets,table,[name])
        return b+cal[name][.05]['scale']*g[name]*d
    timings={name:[] for name in ['six','risk']}
    mem={}
    for name in timings:
        for _ in range(20):call(name)
        torch.cuda.synchronize()
        start=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        call(name)
        torch.cuda.synchronize()
        mem[name]=torch.cuda.max_memory_allocated()-start
    for j in range(9):
        for name in (['six','risk'] if j%2==0 else ['risk','six']):
            torch.cuda.synchronize()
            t=time.perf_counter()
            for _ in range(60):call(name)
            torch.cuda.synchronize()
            timings[name].append((time.perf_counter()-t)*1000/60)
    return dict(batch=256,ms={k:median(v) for k,v in timings.items()},rounds_ms=timings,
                additional_alloc_bytes=mem,ratio_ms=median(timings['risk'])/median(timings['six']),
                ratio_alloc=mem['risk']/mem['six'])


if __name__=='__main__':
    d={str(k):check(k) for k in (2,1)}
    d.update(torch=str(torch.__version__),device=torch.cuda.get_device_name() if DEV=='cuda' else DEV,
             bench=bench())
    (OUT/'checks.json').write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
    print(d)
