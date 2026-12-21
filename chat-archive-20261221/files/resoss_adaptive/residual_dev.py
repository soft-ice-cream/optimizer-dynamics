from residual_net import *
from corrector_dev import split
def experiment():
    tests=[dataset(8192,30200000+20000*j,tag,'test') for j,tag in enumerate(('std','stress'))]
    ms=scales()
    log=[]
    start=time.perf_counter()
    for i in range(5):
        data=dataset(8192,31200000+10000*i,'std','band')
        for n in (256,1024,8192):
            z=take(data,slice(0,n))
            a,b=split(z,n)
            for alpha in (0.,.85):
                def report(mode,fcn,l=1.):
                    for j,test in enumerate(tests):
                        y=test['y'];u=test['base']
                        prev=loss(u,y).mean()
                        value=loss(u+l*fcn(test['x']),y).mean()
                        log.append(dict(rep=i,n=n,case=('std','stress')[j],alpha=alpha,mode=mode,
                              scale=float(l),base=prev,mse=value,gain=prev-value))
                for reg in (64.,512.):
                    q=loo(z,ms,reg,alpha)
                    report('loo'+str(int(reg)),lambda x:ridge_pred(q['w'],x,ms),q['scale'])
                    report('fix'+str(int(reg)),lambda x:ridge_pred(q['w'],x,ms))
                for steps in [48,192]:
                    w=train_net(a,ms,31400000+100*i,steps=steps,alpha=alpha)
                    fn=lambda x:out(ann.norm(x,ms),w)
                    lam=calibrate(b,fn,alpha)
                    report('nn'+str(steps)+'_hold',fn,lam)
                    report('nn'+str(steps)+'_zero',fn)
        print(i,round(time.perf_counter()-start,1),flush=True)
        save('residual_dev',log)
    summary()
def summary():
    log=table('residual_dev')
    for n in [256,1024,8192]:
        t=[]
        for alpha in [0.,.85]:
            for mode in sorted(set(q['mode'] for q in log)):
                rows=[q for q in log if int(q['n'])==n and float(q['alpha'])==alpha and q['mode']==mode]
                v=[np.mean([float(q['gain']) for q in rows if q['case']==s]) for s in ('std','stress')]
                t.append(dict(n=n,alpha=alpha,mode=mode,std=round(1.e6*v[0]),stress=round(1.e6*v[1]),lam=round(float(np.mean([float(q['scale']) for q in rows])),3)))
        print(n,[(r['mode'],r['alpha'],r['std'],r['stress'],r['lam']) for r in sorted(t,key=lambda r:-r['std'])[:6]])
if __name__=='__main__':experiment()
