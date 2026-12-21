"""Independent calibration for strict damage, conditional on using an auxiliary update."""
from certificate import *
from analysis_joint import quant
from scipy.stats import binomtest
LEVEL=.55
INITIAL=False

def onset(b,x):
    return limited(b,np.where(np.maximum.accumulate(np.abs(x),axis=1)>LEVEL,x,0.))

def triggered(a,pre,pos,scale=None):
    a,pre,pos=measurements(a,pre,pos)
    if scale is None:
        scale=json.loads((OUT/'trigger.json').read_text(encoding='utf8'))['conditional']['gamma']
    if not 0<=scale<=1:raise ValueError('invalid scaling')
    output=[]
    for i in range(0,len(a),128):
        sl=slice(i,i+128)
        b,u=raw(a[sl],pre[sl],pos[sl],['joint273'])
        d=onset(b,u[:,0])
        output.append(b+scale*d)
    return np.vstack(output)

def step(g,a,r,conditional):
    active=a>0
    loss=g*(g*a-2*r)
    nn=int(active.sum())
    mistakes=int((loss[active]>0).sum())
    prob=float(binom.cdf(mistakes,nn,.05)) if nn else 1.
    L=max(0.,g*(F+2*D*K)-T)
    h=np.clip(loss-T,0.,L)
    rem=g*envelope()
    if conditional:
        # E[(loss-T)+] <= BUDGET * P(active).
        deviation=h-BUDGET*active+rem
        upper=L+rem if INITIAL else max(L+rem,BUDGET)
    else:
        deviation=h-BUDGET+rem
        upper=L+rem-BUDGET
    logev=float(np.log1p(-.95*deviation/upper).sum()) if upper>0 else 1.e6
    passed=bool(prob<=DELTA and logev>=log(1/DELTA))
    return dict(gamma=g,active_n=nn,errors=mistakes,p=prob,log_e=logev,
                rem=rem,mean_deviation=float(deviation.mean()),accepted=passed)

def calibrate():
    with np.load(OUT/'trigger_cal.npz') as f:a,r=f['v'][:,:2].T
    assert len(a)==COUNT
    selected={}
    for policy in ['conditional','aggregate']:
        rows=[]
        opt=dict(gamma=0.)
        for j in range(1,1001):
            z=step(j/1000.,a,r,policy=='conditional')
            rows.append(z)
            if not z['accepted']:break
            opt=z
        selected[policy]=opt
        write('steps_'+policy,rows)
        print(policy,opt,flush=True)
    (OUT/'trigger.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    return selected

def prepare(split):
    runs=range(32) if split=='cal' else range(1)
    parts={}
    for j in runs:
        if split=='cal':
            rec,_=draw(np.random.SeedSequence([175051 if INITIAL else 175061,j]),2048)
        else:
            seed=175052 if INITIAL else 175062
            rec,_=draw(seed+int(split=='shift'),12000 if split=='test' else 6000,split=='shift')
        for k in range(0,len(rec['a']),128):
            sl=slice(k,k+128)
            a,pre,p,y=[rec[i][sl] for i in ['a','pre','pos','y']]
            b,u=raw(a,pre,p,['joint273'] if split=='cal' else ['joint273','tail273'])
            directions={'v':onset(b,u[:,0])}
            if split!='cal':
                directions.update(plain=limited(b,u[:,0]),tail=u[:,1],joint=u[:,0])
            for name,d in directions.items():
                z=np.column_stack([np.mean(d*d,1),np.mean(d*(y-b),1),np.mean((y-b)**2,1),
                                   np.mean(d!=0.,1),p])
                parts.setdefault(name,[]).append(z)
            if k==0 and split=='test':
                ix=np.r_[np.flatnonzero(np.any(directions['v']!=0,axis=1))[:8],
                         np.flatnonzero(np.all(directions['v']==0,axis=1))[:4]]
                np.savez_compressed(OUT/'trigger_samples.npz',ix=ix,a=a[ix],pre=pre[ix],pos=p[ix],
                                    y=y[ix],b=b[ix],d=directions['v'][ix])
        if (j+1)%8==0:print('calibrated records generated',2048*(j+1),flush=True)
    np.savez_compressed(OUT/f'trigger_{split}.npz',**{k:np.vstack(v) for k,v in parts.items()})

def records(z,g):
    a,r,b,frac,p=z.T
    use=(a>0)&(g>0)
    diff=g*(g*a-2*r)
    nr=int(use.sum())
    errors=int((diff>0).sum())
    def mean(x):return x[use].mean() if nr else np.nan
    if nr:ci=binomtest(errors,nr).proportion_ci()
    return dict(n=len(b),active=nr,coverage=nr/len(b),active_steps=frac.mean()*(g>0),
        base=b.mean(),mse=(b+diff).mean(),gain=-100*diff.mean()/b.mean(),any_errors=errors,wrong=errors/len(b),
        wrong_active=mean(diff>0),low=ci.low if nr else np.nan,high=ci.high if nr else np.nan,
        moderate=(diff>.02).mean(),severe=(diff>.1).mean(),
        severe_active=mean(diff>.1),moderate_active=mean(diff>.02),
        cvar=quant(diff,.01),cvar_active=quant(diff[use],.01) if nr else np.nan,
        max_extra=diff.max(),positive=np.maximum(diff,0.).mean())

def report(selected):
    g=selected['conditional']['gamma']
    h=selected['aggregate']['gamma']
    original=json.loads((OUT/'certificate.json').read_text())['gamma']
    sc=json.loads((OUT/'scales.json').read_text())
    rows=[];sub=[];cirows=[]
    for split in ['test','shift']:
        with np.load(OUT/f'trigger_{split}.npz') as f:d=dict(f)
        for name,m,factor in [('tail_single','tail',sc['tail273']['single']),('joint_both','joint',sc['joint273']['both']),
                ('previous','plain',original),('same_scale','plain',g),('trigger_unscaled','v',1.),
                ('trigger_aggregate','v',h),('trigger_conditional','v',g)]:
            row=dict(split=split,method=name,gamma=factor,**records(d[m],factor))
            rows.append(row)
            if name=='trigger_conditional':
                for pos in POS:
                    z=d[m]
                    sub.append(dict(split=split,pos=pos,**records(z[z[:,4]==pos],g)))
                z=d[m];a,r,b=z[:,:3].T
                x=g*(g*a-2*r);act=a>0
                rng=np.random.default_rng(32171)
                gains=[];tails=[];pop=[]
                for i in range(60):
                    ix=rng.integers(0,len(x),(50,len(x)))
                    gains.extend(-100*x[ix].mean(1)/b[ix].mean(1))
                    pop.extend(np.partition(x[ix],-len(x)//100,axis=1)[:,-len(x)//100:].mean(1))
                    if act.any():
                        sam=rng.choice(x[act],size=(50,act.sum()))
                        tails.extend(quant(v,.01) for v in sam)
                for key,vals in [('gain',gains),('cvar',pop),('cvar_active',tails)]:
                    if len(vals):
                        lo,hi=np.percentile(vals,[2.5,97.5])
                        cirows.append(dict(split=split,key=key,estimate=row[key],low=lo,high=hi))
            print(split,name,*[round(float(row[k]),5) for k in ('gamma','coverage','gain','wrong_active','cvar','cvar_active')])
    write('trigger',rows);write('trigger_groups',sub);write('trigger_ci',cirows)
if __name__=='__main__':
    import sys
    if '--initial' in sys.argv:
        import data
        INITIAL=True
        OUT=OUT/'initial'
        OUT.mkdir(exist_ok=True)
        data.OUT=OUT
        for k in ('certificate.json','scales.json'):
            (OUT/k).write_bytes((OUT.parent/k).read_bytes())
    prepare('cal')
    selected=calibrate()
    prepare('test')
    prepare('shift')
    report(selected)
