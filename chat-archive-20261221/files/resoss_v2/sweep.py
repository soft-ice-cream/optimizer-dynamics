"""Exploratory change of carrier only. Fresh test, frozen main gate weights."""
import torch, argparse, json
from resoss import pitch,features,TAU,controls,SEEDS,load_model,predict,predictors,inputs
from signals import sample
from fit import DEV,restore
from evaluate import OUT,MODELS,savecsv,ratio

_CACHE={}


def estimate(x, threshold=1.15, scores_only=False):
    # Grid of frequency corrections and linear sweeps, centered in the prefix.
    n=x.shape[1]
    key=(x.device,n,x.dtype)
    if key not in _CACHE:
        k=torch.arange(1-n,1,device=x.device,dtype=x.dtype)
        centered=k+(n-1)/2
        df,dv=torch.meshgrid(torch.arange(-22,23,device=x.device,dtype=x.dtype)/4096,
                            torch.arange(-5,6,device=x.device,dtype=x.dtype)*.0015,indexing='ij')
        df,dv=df.flatten(),dv.flatten()
        kernel=torch.exp(-1j*TAU*(centered[:,None]*df+centered[:,None].square()*dv/(2*n)))
        _CACHE[key]=(k,df,dv,kernel,kernel.square(),len(df)//2)
    k,df,dv,k1,k2,origin=_CACHE[key]
    f=pitch(x)
    osc=torch.exp(-1j*TAU*f[:,None]*k)
    a=(x*osc)@k1
    b=(x*osc.square())@k2
    power=a.abs().square()+b.abs().square()
    score,idx=power.max(1)
    if scores_only: return score/power[:,origin].clamp_min(1.e-12)
    idx=torch.where(score>threshold*power[:,origin],idx,origin)
    return f+df[idx]+dv[idx]*((n-1)/(2*n)),dv[idx]


@torch.no_grad()
def adaptive_predict(model,x,h,n=512,threshold=None):
    if threshold is None:
        threshold=json.loads((OUT/'threshold.json').read_text(encoding='utf8'))['threshold']
    ck,net=model
    f,v=estimate(x[:,:n],threshold)
    ft=features(x,h,n,ck['direction'],known=f,sweep=v,controls=False)
    b,d=predictors(ft,ck['coef'])
    g=ck['scale']*net(inputs(ft,b,d,'risk'))
    return b+g*d,g


@torch.no_grad()
def run(conservative=False):
    rows=[]
    if conservative:
        scores=[]
        for i in range(32):
            xx=sample(512,741010+i,DEV,locked=(i%2==0))[0]
            scores.append(estimate(xx[:,:512],scores_only=True))
        threshold=float(torch.quantile(torch.cat(scores),.999))
        (OUT/'threshold.json').write_text(json.dumps(dict(threshold=threshold)),encoding='utf8')
        print('Calibrated threshold',threshold)
    else:
        threshold=1.15
    seed=615911 if conservative else 518271
    for band in (2,1):
        models=[restore(MODELS/f'all_{band}_{s}.pt') for s in SEEDS]
        for drift in [0.,.0025,-.005,.005]:
            records=[]
            for reg in [True,False]:
                for j in range(8):
                    x,h,y,br,f=sample(512,seed+band*100+j+20*int(reg),DEV,direction=band,locked=reg,drift=drift)
                    fa,v=estimate(x[:,:512],threshold)
                    pack=[(fa-f).abs(),(v-drift).abs(),(v!=0).float()]
                    for mode in ['fixed','sweep']:
                        ft=features(x,h,512,band,known=fa if mode=='sweep' else None,
                                    sweep=v if mode=='sweep' else None,controls=False)
                        for name in ['six','risk']:
                            l=[]
                            for co,net,table,cal in models:
                                b,d,g=controls(ft,co,net,table,[name])
                                e=b+d*g[name]*cal[name][.05]['scale']-y
                                l.append(e.abs().square())
                            pack.append(torch.stack(l).mean(0))
                    records.append(torch.stack(pack))
            values=torch.cat(records,1).double().cpu()
            for i,name in enumerate(['six','risk']):
                fixed=values[3+i].chunk(2)
                tuned=values[5+i].chunk(2)
                r,lo,hi=ratio(tuned,fixed)
                row=dict(band=band,drift=drift,method=name,baseline=values[3+i].mean().item(),
                         adaptive=values[5+i].mean().item(),ratio=r,lo95=lo,hi95=hi,
                         boundary_freq_mae=values[0].mean().item(),slope_mae=values[1].mean().item(),
                         changed=values[2].mean().item())
                rows.append(row)
                print(band,drift,name,round(row['baseline'],4),round(row['adaptive'],4),round(r,4),flush=True)
    savecsv('conservative.csv' if conservative else 'sweep.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--conservative',action='store_true')
    run(parser.parse_args().conservative)
