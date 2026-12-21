"""Development-only common sensitivity check for regressors in all components."""
from graphchallenge_mixture import *
def study():
    out=[]
    for i in (1,3,2,0):
        tr,y,lab=observations(i,start=1880600000,ntr=1024,ntest=1536)
        t=time.perf_counter()
        for factor in (1.,.98,.96,.94,.92,.90,.88,.84):
            cal=calibration(tr,atten=factor)
            p=apply(y,lambda x:predict(x,cal),batch=256)
            v=metric(lab,p)
            out.append(dict(i=i,gain=factor,**v))
        print(i,round(time.perf_counter()-t,3),[(r['gain'],round(r['loss'],6))for r in out if r['i']==i],flush=True)
        save('graphchallenge_scale_dev',out)
    print([round(np.mean([r['loss']for r in out if r['gain']==z['gain']]),7)for z in out[:8]])
if __name__=='__main__':study()
