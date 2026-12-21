"""Long-grid follow-up after the failed raw four-step run. No record removal."""
import cost_reliability as c
from audit_control.deterministic import trajectory
import numpy as np
def guarded(steps):
    def callback(par,start,eps):
        with np.errstate(over='ignore',invalid='ignore'):
            r=trajectory(par,start,steps=steps,eps=eps,grid=(1,))[:,0]
            bad=(~np.isfinite(r).all(1))|(np.square(abs(r)).sum(1)>200.)
        if bad.any():
            decay=np.exp(-par['gamma'][bad]*eps)
            deterministic=start[bad]*decay
            deterministic[:,1]*=np.exp(1j*par['delta'][bad]*eps)
            r[bad]=deterministic
        return r
    return callback
if __name__=='__main__':
    import json
    info=json.loads((c.HERE/'cost_stability.json').read_text())
    for step in (3,4,8):
        if any(rep['steps']==step and rep['failed'] for rep in info):
            key='raw'+str(step)
            del c.OPTIONS[key]
            c.OPTIONS[key+'_guard']=dict(stepfn=guarded(step))
    c.NAMES=('one','two','three','orbit',*c.OPTIONS)
    with c.threadpool_limits(limits=1):
        c.run(np.array([5,10,20,40]),686100,'long')
