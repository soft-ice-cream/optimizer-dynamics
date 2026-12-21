"""Independent, simulation-only check for unbounded raw upper-tail mean."""
from predict import *
from simulate import draw
from scipy.stats import binom,norm
from math import log
COUNT=65536
T=.02
K=4.2
D=.5
F=.4
S2=1+(.12*1.9)**2
DELTA=.025
BUDGET=.01*(.10-T)
def envelope():
    a=K/np.sqrt(S2)
    return D/K*2*S2*(a*norm.pdf(a)+(1-a*a)*norm.sf(a))
def get_raw():
    parts=[]
    for j in range(32):
        seed=np.random.SeedSequence([175041,j])
        rec,_=draw(seed,2048)
        for k in range(0,len(rec['pos']),128):
            sl=slice(k,k+128)
            b,u=raw(rec['a'][sl],rec['pre'][sl],rec['pos'][sl],['joint273'])
            d=limited(b,u[:,0])
            assert (np.mean(d*d,1)<=D*D+1.e-12).all()
            assert (np.mean(np.maximum(0,d*(2*b+d)),1)<=F+1.e-12).all()
            parts.append(np.column_stack([np.mean(d*d,1),np.mean(d*(rec['y'][sl]-b),1)]))
        if j%8==7:print('independent calibration',len(parts)*128,flush=True)
    np.savez_compressed(OUT/'bound_stats.npz',v=np.vstack(parts))
def evaluate(g,A,R):
    harm=g*(g*A-2*R)
    count=int((harm>T).sum())
    p=float(binom.cdf(count,len(A),.05))
    bound=g*(F+2*D*K)
    margin=BUDGET-g*envelope()
    level=max(0.,bound-T)
    Z=np.clip(harm-T,0.,level)
    if margin<0:raise ValueError('tail envelope exceeds budget')
    if level<=margin:loge=1.e6
    else:loge=float(np.log1p(.95*(margin-Z)/(level-margin)).sum())
    # Only the bound on E[(X-T)+] invokes the simulation law.
    return dict(gamma=g,count=count,p_binomial=p,level=level,r=g*envelope(),margin=margin,
               log_e=loge,mean_z=float(Z.mean()),frequency_ok=bool(p<=DELTA),
               mean_ok=bool(loge>=log(1/DELTA)))
def run():
    with np.load(OUT/'bound_stats.npz') as f:A,R=f['v'].T
    assert A.shape==(COUNT,)
    sweep=[];g=0.
    for i in range(1,1001):
        row=evaluate(i/1000.,A,R)
        sweep.append(row)
        if not row['frequency_ok'] or not row['mean_ok']:break
        g=i/1000.
    write('certificate_steps',sweep)
    report=evaluate(g,A,R)
    report.update(n=len(A),K=K,D=D,F=F,sigma2=S2,unscaled_remainder=envelope(),
                  alpha_per_test=DELTA,step=.001,t=T,threshold_log_e=log(1/DELTA))
    (OUT/'certificate.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report,flush=True)
    return g
if __name__=='__main__':
    get_raw()
    run()
