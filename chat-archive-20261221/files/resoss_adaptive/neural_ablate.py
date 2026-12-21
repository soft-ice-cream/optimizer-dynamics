from cost_adapt import *
from confirm_test import compare,direct
from intervention import MODELS
from resonance import posterior
from collections import defaultdict
PRIOR=('constant','diag','linear','gauge','phase','wrong')
DISTR=('band','avg','d3','none','step')
ABL=[('constant',d) for d in DISTR]+[(m,'band') for m in PRIOR[1:]]+[('diag','none')]
MODELS_DIR=ROOT/'neural'
TRAIN_N=16384;TEST_N=32768;REPS=12
def context(n,seed,tag='std',test=False):
    main=[];other=defaultdict(list)
    for j in range(n//512):
        u=seed+j*100
        if test:x,y=levels.sample(512,u,tag=='stress','raw')
        else:x,y=arrays(512,u,'std','band')
        d=dict(x=fast(x),y=transform(x,y))
        for m in PRIOR:
            if m=='constant':d[m]=real_predict(x,'coarse',.06,True)[0]
            else:d[m]=posterior(x,MODELS[m])[0]
        main.append(d)
        if not test:
            for typ in DISTR[1:]:
                if typ=='step':z,b=levels.sample(512,u,False,'step')
                else:z,b=arrays(512,u,'std',typ)
                f=dict(x=fast(z),y=transform(z,b),constant=real_predict(z,'coarse',.06,True)[0])
                if typ=='none':f['diag']=posterior(z,MODELS['diag'])[0]
                if typ=='avg':assert abs(z-x).max()<1e-12
                other[typ].append(f)
    groups={k:join(v) for k,v in other.items()}
    groups['band']=join(main)
    return groups
def view(z,k):
    return dict(x=z['x'],y=z['y'],base=z[k])
def learn():
    MODELS_DIR.mkdir(exist_ok=True)
    t=time.perf_counter()
    ms=scales()
    ix=[]
    for j in range(REPS):
        seed=43000000+j*20000
        all_z=context(TRAIN_N,seed)
        for m,d in ABL:
            z=view(all_z[d],m)
            a,b=split(z,TRAIN_N)
            w=train_net(a,ms,43600000+100*j,steps=320,alpha=0.)
            s=calibrate(b,lambda x:out(ann.norm(x,ms),w))
            np.savez_compressed(MODELS_DIR/f'{j}_{m}_{d}.npz',*w,scale=s)
            ix.append(dict(rep=j,prior=m,data=d,seed=seed,lam=s))
        print('ablation trained',j,round(time.perf_counter()-t,1),flush=True)
        save('ablate_index',ix)
def evaluation():
    ms=scales()
    for j,tag in enumerate(['std','stress']):
        z=context(TEST_N,44000000+j*100000,tag,True)['band']
        xx=ann.norm(z['x'],ms)
        def error(coef):
            a,b,c=z['y'].transpose(2,0,1)
            assert abs(c-b*a.conj()).max()<1e-12
            d,g=coef.transpose(2,0,1)
            return (abs(d+g*a-b)**2).reshape(-1,512,4).mean(1)
        g=defaultdict(list)
        for m in PRIOR:g[m].append(error(z[m]))
        for m,d in ABL:
            for i in range(REPS):
                with np.load(MODELS_DIR/f'{i}_{m}_{d}.npz') as f:
                    w=[f[f'arr_{l}'] for l in range(6)]
                    s=float(f['scale'])
                delta=out(xx,w)
                g[m+'_'+d].append(error(z[m]+s*delta))
                g[m+'_'+d+'_full'].append(error(z[m]+delta))
        np.savez_compressed(ROOT/f'ablate_{tag}.npz',**{k:np.stack(v) for k,v in g.items()})
        print('evaluated',tag,flush=True)
def report_ablation():
    scores=[];contrasts=[]
    for tag in ['std','stress']:
        with np.load(ROOT/f'ablate_{tag}.npz') as f:U=dict(f)
        for m,x in U.items():
            scores.append(dict(case=tag,method=m,mean=x.mean(),sd=x.mean((1,2)).std(ddof=1) if len(x)>1 else 0.,
                 **{'lag'+str(h):x[:,:,i].mean() for i,h in enumerate(GRID)}))
            for ref,v in U.items():
                if ref==m:continue
                contrasts.append(dict(case=tag,method=m,ref=ref,**compare(x,v,True)))
        for r in scores:
            if r['case']==tag and '_full' not in r['method']:print(tag,r['method'],round(r['mean'],6))
    save('neural_scores',scores);save('neural_contrasts',contrasts)
if __name__=='__main__':
    if '--table' not in sys.argv:learn();evaluation()
    report_ablation()
