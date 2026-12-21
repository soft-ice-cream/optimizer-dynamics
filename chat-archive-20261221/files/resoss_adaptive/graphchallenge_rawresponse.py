"""Estimate a single response gain and temperature for the displacement filter.
After development of the front end, neither coefficient sees any graph labels.
"""
from graphchallenge_bridge import *
from graphchallenge_rawmix import tables
def raw_summary(y,cal):
    s,h=differentiate(tables(y,cal)[:,:,None])
    return s.ravel(),h.ravel()
def estimate(y,cal,seed,h=DT):
    if y.shape[1]!=2:raise ValueError('Need two independent null recordings per row.')
    d=draw(y,cal,seed)
    q=source(y,d,'carrier',seed)
    A=np.broadcast_to(np.array([[0.,1.],[1.,0.]]),(len(y),2,2))
    sp=raw_summary(apply_force(y,d,q,A,h),cal)[0]
    sm=raw_summary(apply_force(y,d,q,A,-h),cal)[0]
    s,H=raw_summary(y,cal)
    return np.column_stack([s,H,(sp-sm)/(2.*h)])
def calibrate_raw(train,seed,h=DT,batch=128):
    if train.ndim!=4 or train.shape[0]*train.shape[1]%2:raise ValueError('Even number of records required')
    y=train.reshape(-1,2,*train.shape[-2:])
    cal=calibration(train)
    s,H,C=np.concatenate([estimate(y[j:j+batch],cal,seed+j//batch,h)for j in range(0,len(y),batch)]).T
    U=np.mean(s**2);H=H.mean();C=C.mean()
    if min(U,H,C)<=0.:raise ArithmeticError('Invalid information')
    return cal,dict(gain=C/H,beta=H/U,info=U,H=H,C=C)
def infer(F,fit,kind='response'):
    a,b=fit['gain'],fit['beta']
    if kind=='response':pass
    elif kind=='gain':b=1.
    elif kind=='temperature':a=1.
    elif kind=='raw':a=b=1.
    elif kind=='raw97':a=.97;b=1.
    else:raise ValueError(kind)
    return fastbp(b*evaluate(F,a),F.shape[1])
def estimate_score(y,cal,fit):
    return infer(tables(y,cal)[:,:,None],fit)
