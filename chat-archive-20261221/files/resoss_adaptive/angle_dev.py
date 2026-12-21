"""Independent development before a fresh comparison. Not a confirmatory dataset."""
from angle_net import *
def develop():
    arms=list(PARTS)+['hist']
    tests=[collect(tag,'raw',8192,30200000+20000*j,True) for j,tag in enumerate(('std','stress'))]
    log=[];t0=time.perf_counter()
    for r in range(4):
        data=collect('std','band',8192,30300000+10000*r,True)
        for mode in arms:
            x=fixed(data,mode)
            model=train(x,data['label'],480,30400000+100*r)
            for j,z in enumerate(tests):
                y=direct(predict(fixed(z,mode),model),z['label'])
                log.append(dict(case=['std','stress'][j],rep=r,mode=mode,features=x.shape[1],params=sum(a.size for a in model[1]),mse=y.mean(),
                   **{'lag'+str(h):y[:,i].mean() for i,h in enumerate(GRID)}))
        print('development',r,round(time.perf_counter()-t0,2),flush=True)
        save('angle_dev',log)
    for mode in arms:
        print(mode,*[round(np.mean([a['mse'] for a in log if a['case']==tag and a['mode']==mode]),6) for tag in ('std','stress')])
if __name__=='__main__':develop()
