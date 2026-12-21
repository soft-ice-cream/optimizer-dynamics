from lift_rotation import *
from orbit_test import decisions
METHODS=('avg','d3','d8','direct')
NAMES=[s+'_'+str(l) for s in METHODS for l in (1,5)]+['partial_5']
def training_set(name,seed,lam):
    sol,L=name.split('_')
    L=int(L)
    if sol in ('direct','partial'):return carousel(3840//L,seed,L,lam=lam,rotate_noise=sol=='direct')
    return paths(3840//L,seed,.06,lam,'raw' if L==1 else 'orbit5',solver=sol)
def report(rows):
    stat=[];contrast=[]
    for k in (0,1):
        lam=(.5,1.)[k]
        a={name:[v for v in rows if v['method']==name and float(v['lam'])==lam] for name in NAMES}
        rate={name:np.array([float(z['rate']) for z in x]) for name,x in a.items()}
        if not len(rate['avg_1']):continue
        for name in NAMES:
            r=rate[name]
            q,l,h=ci(r)
            t=np.array([float(v['seconds']) for v in a[name]])
            stat.append(dict(lam=lam,method=name,power=q,low=l,high=h,median=np.median(t),reps=len(r)))
            for ref in NAMES:
                if ref==name:continue
                u,b,c=ci(r-rate[ref])
                contrast.append(dict(lam=lam,method=name,ref=ref,diff=u,low=b,high=c))
    save('lift_stats',stat);save('lift_differences',contrast)
def run():
    rows=[];bank={}
    for j in range(16):
        for i,lam in enumerate((.5,1.)):
            seed=230000000+i*2000000+j*50000
            test=240000000+i*2000000+j*50000
            norm=normalizer(seed,.06,'slim')
            group=512 if i==0 else 64
            X=hs.measured(32768,test,.06,False,True,lam)
            h=representation(X,kind='slim')
            rng=np.random.default_rng(seed+90)
            pred={};times={}
            for k in rng.permutation(NAMES):
                t=time.perf_counter()
                x=training_set(k,seed+2000,lam)
                m=fit(encode(x,kind='slim'),norm,'raw' if x.shape[1]==1 else 'orbit5',.3,seed+10000,steps=60,rows=480)
                times[k]=time.perf_counter()-t
                pred[k]=forward(h,m,norm)
            p=decisions(np.column_stack([pred[v] for v in NAMES]),group,test+20000)
            bank[f'k{i}_r{j}']=p
            for k,name in enumerate(NAMES):
                rows.append(dict(lam=lam,rep=j,method=name,seconds=times[name],
                   rate=(p[:,0,k]<=5).mean(),groups=len(p),eff=pred[name].real.mean()/np.sqrt((abs(pred[name])**2).mean()*.5)))
            print(j,lam,round(sum(times.values()),2),flush=True)
        save('lift_cases',rows)
        np.savez_compressed(ROOT/'lift_p.npz',names=NAMES,**bank)
        if j in (3,7,11,15):report(rows)
if __name__=='__main__':run()
