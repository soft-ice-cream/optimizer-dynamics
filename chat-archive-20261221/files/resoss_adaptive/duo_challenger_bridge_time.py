"""Wall times for the frozen degree-four gate and the new observation model.

Reuse the first bridge diagnostic seed. This is a timing repeat only.
No test truth, scores, tuning, or new performance replicates are used.
"""
from common import *
import platform
import scipy
import numba
import duo_challenger_bridge as bc
import duo_challenger_newton as nt
import duo_challenger_study as test
import duo_physics as ph
import duo_precision as dp
import duo_moments as dm
import duo_obs as obs
from duo_plan import AMP,K
def draw(m,s):
    d=ph.draws(256,K,m,s)
    t=np.random.default_rng(s+1000).uniform(-AMP,AMP,(256,2))
    return d,t
def measure(m,s,ytest,run):
    timer=time.perf_counter
    tick=timer()
    def batch(j):
        d,t=draw(m,s+j)
        y,L=ph.labels(d,m,t,blind=True)
        law=obs.teacher(d,m,y)
        B=dp.gate(law,law['M'],degree=4)[0]
        return y,dm.correct(t,L['fc'],B,4)
    train=[batch(j)for j in range(8)]
    t1=timer()
    def combine(v):
        a=[bc.features(y,m)for y in v]
        return {k:np.concatenate([t[k]for t in a])for k in a[0]}
    y=combine([v[0]for v in train])
    tr=dict(y=y,m=m,label_local4=np.concatenate([v[1]for v in train]))
    t2=timer()
    model=nt.solve_case(tr,2048,[('C4','local4',.015)])['C4']
    t3=timer()
    obs_test=combine(ytest)
    t4=timer()
    out=test.predict_one(obs_test,model,'C4')
    t5=timer()
    # Also time one-record calls, where Python setup is appreciable.
    one=[]
    for j in range(10):
        start=timer()
        p=test.predict_one(bc.features(ytest[0][j:j+1],m),model,'C4')
        one.append((timer()-start)*1000.)
        assert np.max(abs(p[0]-out[j]))<1.e-10
    assert np.isfinite(out).all() and out.shape==(1024,3)
    fit=model['setup']+model['fit']
    return dict(m=m,run=run,seed=s,n=2048,test=1024,label=t1-tick,features=t2-t1,
                fit=fit,audit=t3-t2-fit,full=t3-tick,excluding_audit=t2-tick+fit,
                predict_features=t4-t3,predict_integrals=t5-t4,
                predict_ms_per_record=(t5-t3)*1000./len(out),single_ms=np.median(one),
                processor=platform.processor(),python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__)
def run():
    rows=[]
    for m in (1,2,3):
        s=2035000000+m*300000
        ytest=[ph.labels(d,m,t,fast=True)[0]for d,t in (draw(m,s+5000+j)for j in range(4))]
        measure(m,s,ytest,-1)
        for j in range(3):
            rows.append(measure(m,s,ytest,j))
        save('duo_challenger_bridge_time',rows)
        print(m,{k:round(float(np.median([v[k]for v in rows[-3:]])),6)
                 for k in ('label','features','fit','full','excluding_audit','predict_features',
                           'predict_integrals','predict_ms_per_record','single_ms')},flush=True)
if __name__=='__main__':run()
