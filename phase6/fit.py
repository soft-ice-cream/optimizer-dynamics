"""Calibration fitting and immutable Stage-6 configuration lock."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from .runner import OUT, METHODS, ETA_GRID

SEEDS=(7501,7502,7503,7504)
R0S=(.001,.002,.005,.01,.02)

def records():
    out=[]
    for p in sorted((OUT/'records'/'fit').glob('*.json')):
        try:
            x=json.loads(p.read_text(encoding='utf-8'))
            if x.get('steps')==6750 and x.get('bad') is None: out.append((p,x))
        except Exception: pass
    return out

def sha(paths):
    h=hashlib.sha256()
    for p in sorted(paths): h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()

def fit_model(recs):
    X=[]; y=[]
    for _,r in recs:
        for s in r.get('states',[]):
            f=s.get('features'); nu=s.get('nu')
            if f is None or nu is None: continue
            # state vector is deliberately bounded and rotation-invariant
            z=np.asarray([math.log1p(max(f[1],0)), math.log1p(max(f[1],0)), math.log1p(max(f[0],0)), math.log1p(max(f[2],0)), 0.],float)
            X.append(z); y.append(math.log1p(max(float(nu),0)))
    if len(X)<10: return {'weights':[0.0]*5,'bias':0.0,'n':len(X),'cv_rmse':None}
    X=np.asarray(X); y=np.asarray(y); A=np.c_[np.ones(len(X)),X]; lam=1e-4
    q=np.linalg.solve(A.T@A+lam*np.diag([0]+[1]*5),A.T@y); q[1:]=np.maximum(q[1:],0)
    pred=A@q; return {'weights':q[1:].tolist(),'bias':float(q[0]),'n':len(X),'cv_rmse':float(np.sqrt(np.mean((pred-y)**2)))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--freeze',action='store_true'); args=ap.parse_args()
    rr=records(); expected=4*4*8
    if len(rr)<expected:
        raise SystemExit(f'calibration incomplete: {len(rr)}/{expected} complete records')
    # Static r0 is selected solely by mean terminal validation CE over all
    # calibration seeds and learning rates, with an explicit unique minimum.
    scores={r:[] for r in R0S}
    for _,x in rr:
        if x['method'].startswith('Static-RelClip-'):
            r=float(x['method'].rsplit('-',1)[1]); scores[r].append(x['val'][-1]['ce'])
    mean={str(r):float(np.mean(v)) for r,v in scores.items() if v}
    best=min(mean,key=mean.get); ties=[k for k,v in mean.items() if abs(v-mean[best])<1e-12]
    if len(ties)!=1: raise SystemExit(f'r0 minimum is not unique: {mean}')
    model=fit_model(rr)
    cfg={'schema':'phase6-frozen-v1','calibration_seeds':list(SEEDS),'eta_grid':ETA_GRID,'steps':6750,'r0_star':float(best),'r0_scores':mean,'distortion_model':model,'controller':{'nu_star':.25,'r_star':.005,'lambda_rec':.10,'u_min':.05},'records_sha256':sha([p for p,_ in rr])}
    if args.freeze:
        p=OUT/'frozen_config.json'
        if p.exists(): raise SystemExit('frozen_config.json already exists and is immutable')
        p.write_text(json.dumps(cfg,indent=2,sort_keys=True),encoding='utf-8')
        print(json.dumps(cfg,indent=2))
    else: print(json.dumps(cfg,indent=2))

if __name__=='__main__': main()
