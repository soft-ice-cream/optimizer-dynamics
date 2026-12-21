"""Descriptive clock-scale audit. Trigger access only in this diagnostic module."""
from rotorx_time_data import *
def rate(u):
    return np.angle(np.sum(u[:,1:]*u[:,:-1].conj(),axis=1))
def quality(v):
    u=unit(v)
    return abs(np.mean(u[:,1:]*u[:,:-1].conj(),axis=1))
def slope(x,t,f,dt):
    assert len(x)%4==0 and len(t)==len(f)==len(x)
    omega=2.*np.pi*dt*f
    ratio=angle(rate(x)-rate(t))/(omega+rate(t))
    k=np.argmax(quality(x).reshape(-1,4),axis=-1)
    top=ratio.reshape(-1,4)[np.arange(len(k)),k]
    return top.repeat(4),ratio
def inputs(tag):
    d=records(tag,2,False)
    aux=load(capture(tag));ref=load(file(tag))
    assert np.array_equal(aux['index'],ref['index'][::4])
    lamp=aux['light'].astype(complex).repeat(4,axis=0)
    dt=RANGES[tag][1]/FS
    x=d['hist'][:,:,0]
    a,b=slope(x,lamp[:,:H],d['frequency'],dt)
    return d,lamp,a,b
def calibration(tag):
    d,p,est,channels=inputs(tag)
    tr,_,rate0,_=inputs('tail')
    folds=[];cv=np.zeros_like(est)
    for g in np.unique(d['ids']):
        sel=d['ids']==g
        i=np.flatnonzero(sel)[0]
        keep=(tr['frequency']!=d['frequency'][i])&(tr['condition']!=d['condition'][i])
        assert np.unique(tr['source'][keep]).size==750
        med=[np.median(rate0[tr['ids']==h])for h in np.unique(tr['ids'][keep])]
        assert len(med)==15
        cv[sel]=np.median(med)
        folds.append(dict(split=tag,group=g,n=len(sel[sel])//4,cv=cv[i],observed=np.median(est[sel]),
                      q10=np.quantile(est[sel],.1),q90=np.quantile(est[sel],.9),
                      **{'channel'+str(k):np.median(channels[sel][k::4])for k in range(4)}))
    return d,p,est,cv,folds
def angles(lamp,delta,f,dt):
    t=np.arange(lamp.shape[1])
    ang=np.unwrap(np.angle(lamp),axis=1)
    return unit(lamp)*char(delta[:,None]*(ang+2.*np.pi*dt*f[:,None]*t))
def check():
    summary=[];rows=[];groups=[]
    for tag in ('tail','short'):
        d,lamp,inside,cv,fold=calibration(tag)
        groups+=fold
        dt=RANGES[tag][1]/FS
        a=[('raw',np.zeros_like(inside)),('guess',np.full_like(inside,-1./256.)),('cross',cv),('self',inside)]
        for m in (2,3,4):
            d=records(tag,m,True)
            f=d['frequency'];q=widths(tag)
            x,y=unit(d['hist']).transpose(2,0,1)
            ref=unit(d['ref'][:,:q]);truth=d['target']
            for k,delta in a:
                u=angles(lamp,delta,f,dt);v=u[:,:H];z=u[:,T[:q]]
                pred=(y*v.conj()**m).mean(1)[:,None]*z**m
                error=abs(truth-pred)**2
                frame=((x*v.conj()).mean(1)[:,None]*z)
                phase=abs(np.angle(frame*ref.conj()))
                for g in np.unique(d['ids']):
                    idx=d['ids']==g
                    rows.append(dict(split=tag,m=m,key=k,group=g,angle=phase[idx].mean(),risk=error[idx].mean(),
                         **{'angle'+str(j):phase[idx][j::4].mean()for j in range(4)},
                         **{'risk'+str(j):error[idx][j::4].mean()for j in range(4)}))
                summary.append(dict(split=tag,m=m,key=k,phase=phase.mean(),mse=error.mean(),
                    phase_median=np.median(phase),q1=np.mean(error[:,0]),qlast=np.mean(error[:,-1])))
        print(tag,'raw slopes (median,10%,90%)',np.quantile(inside,[.5,.1,.9]),'cv',np.quantile(cv,[.5,.1,.9]))
    write('lamp_folds',groups);write('lamp_checks',rows);write('lamp_means',summary)
    for r in summary:print(r['split'],r['m'],r['key'],round(r['phase'],5),round(r['mse'],5))
if __name__=='__main__':check()
