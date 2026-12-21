"""Fresh replication for magnitude of failures. Always score the measured target."""
from data import *
from simulate import draw
from score import cap,rank,row
from predict import run_net,history,weight
METHODS=[name+str(seed) for seed in SEEDS for name in ['mse','tail','square']]
STREAMS={'cal':(951061,1200,False),'test':(951062,6000,False),
         'altcal':(951063,1200,True),'shift':(951064,3600,True)}

def generate(split):
    d,_=draw(*STREAMS[split])
    a,pre,pos,b=inputs(d,history())
    e=d['y']-b
    vals=np.empty((len(e),len(METHODS),2))
    for j in range(0,len(b),128):
        k=slice(j,j+128)
        x=features(a[k],pre[k],pos[k],b[k])
        for i,name in enumerate(METHODS):
            v=run_net(x,weight(name)).astype(float)
            vals[k,i,0]=np.mean(v*v,1)
            vals[k,i,1]=np.mean(v*e[k],1)
    np.savez_compressed(OUT/f'repeat_{split}.npz',v=vals,base=np.mean(e*e,1))
    print('finished',split,flush=True)

def analyze():
    def openfile(split):
        with np.load(OUT/f'repeat_{split}.npz') as f:return f['v'],f['base']
    c,_=openfile('cal')
    alt,_=openfile('altcal')
    r=rank(1200,.05,.05)
    s=rank(1200,.05,.025)
    print('ranks',r,s)
    table=[];pairs=[];coeffs={}
    for split in ['test','shift']:
        v,b=openfile(split)
        losses={}
        for j,name in enumerate(METHODS):
            c1=np.sort(cap(c[:,j]))
            c2=np.sort(cap(alt[:,j]))
            coeffs[name]=dict(full=1.,original=c1[r-1],both=min(c1[s-1],c2[s-1]))
            for policy,g in coeffs[name].items():
                x=g*(g*v[:,j,0]-2*v[:,j,1])
                losses[name,policy]=x
                stats=row(b,x,np.full(len(x),g),np.ones(len(x),bool),True)
                table.append(dict(split=split,method=name,policy=policy,**stats))
                if name.endswith('273') and policy!='full':
                    print(split,name,policy,*[round(float(stats[k]),5) for k in ['scale','mse','gain','violation','worst1']])
        for policy in ['original','both']:
            a=losses['square273',policy];d=losses['tail273',policy]
            rng=np.random.default_rng(95031)
            nr=int(np.ceil(.01*len(a)))
            worst=lambda v:np.partition(v,-nr,axis=-1)[...,-nr:].mean(-1)
            gains=[];tails=[]
            for _ in range(40):
                idx=rng.integers(0,len(a),(100,len(a)))
                gains.extend(100*(d[idx]-a[idx]).mean(1)/(b+d)[idx].mean(1))
                tails.extend(worst(d[idx])-worst(a[idx]))
            lo,hi=np.percentile(gains,[2.5,97.5])
            sl,sh=np.percentile(tails,[2.5,97.5])
            pairs.append(dict(split=split,policy=policy,gain=100*(d-a).mean()/(b+d).mean(),
                             low=lo,high=hi,tail_reduction=worst(d)-worst(a),tail_low=sl,tail_high=sh))
    write('severity',table)
    write('severity_pairs',pairs)
    (OUT/'severity_scales.json').write_text(json.dumps(coeffs,indent=2),encoding='utf8')

if __name__=='__main__':
    for split in ['cal','altcal','test','shift']:generate(split)
    analyze()
