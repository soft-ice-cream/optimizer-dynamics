"""Pilot choices in the locally rotated frame."""
from common import np,time,save
from ends_audit_dev import sample,CASES,score,AMP
from ends_audit_direct import predict as direct
from ends_audit_local import predict
from ends_data import external

CHEAP=dict(thermal=1,clock=2,sensor=5)
CONFIGS=dict(local={},stationary=dict(moving=False),cheap=CHEAP,
             cheap2=dict(**CHEAP,passes=2),no_bias=dict(**CHEAP,bias=False),
             coarse=dict(**CHEAP,shrink=.25),fine=dict(**CHEAP,shrink=4.),
             fast=dict(thermal=1,clock=1,sensor=3),fixed=dict(thermal=2,clock=3,sensor=0),
             simple=dict(thermal=1,clock=2,sensor=0))
def run():
    rows=[]
    for i in range(len(CASES)):
        for u in range(1,5):
            y,dst,seed,m,K,c,tau,b=sample(i,u,256)
            for key in ('external','polar','moving',*CONFIGS):
                t=time.perf_counter()
                if key=='external':p=external(y,m,tau)
                elif key in ('polar','moving'):p=direct(y,m,tau,chart=key)
                else:p=predict(y,m,tau,**CONFIGS[key])
                elapsed=time.perf_counter()-t
                vals=score(*np.split(p,2),dst,(AMP*b)**2,True)
                rows.append(dict(i=i,m=m,K=K,c=c,seed=seed,key=key,seconds=elapsed,**vals))
        save('ends_audit_local_dev',rows)
        print(i,m,K,c,*[f"{k} {np.mean([x['gain']for x in rows if x['i']==i and x['key']==k]):.4f}"for k in ('external','polar','moving',*CONFIGS)],flush=True)
if __name__=='__main__':run()
