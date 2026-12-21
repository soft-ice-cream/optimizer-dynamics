"""Diagnostic, after anchor test. Same strong reference for every unscaled and projected estimate."""
from anchor import sim,np,OUT,POS,write,NAMES,TOL
from protected import batch
from scipy.stats import binomtest
def main():
    t,b0,b,p=sim(90834113,6000)
    methods=['fixed','bank288','gru','enhanced']+NAMES
    z=np.empty((len(b),len(methods),b.shape[1]))
    z[:,0]=b0
    for pos in POS:
        ids=np.flatnonzero(t['pos']==pos)
        for i in range(0,len(ids),96):
            ix=ids[i:i+96]
            r,_=batch(t['a'][ix],t['pre'][ix],pos)
            z[ix,1:4]=r[:,[0,3,4]]
    with np.load(OUT/'anchor.npz') as f:
        g=np.sort(f['caps'],axis=0)[47]
        for j,name in enumerate(NAMES):
            base=b if j else b0
            z[:,4+j]=base+g[j]*(p[:,j]-base)
            np.testing.assert_allclose(((z[:,4+j]-t['y'])**2).mean(1),f[name][:,0],atol=1.e-10)
    scores=((z-t['y'][:,None])**2).mean(2)
    m=((b-t['y'])**2).mean(1)
    delta=scores-m[:,None]
    u=z-b[:,None]
    fail=(u*(u-2*(t['mu']-b)[:,None])).cumsum(2).max(2)>1e-8
    rows=[]
    for j,name in enumerate(methods):
        d=delta[:,j]
        either=(d>TOL+1.e-10)|fail[:,j]
        ci=binomtest(int(either.sum()),len(m)).proportion_ci()
        row=dict(method=name,mse=scores[:,j].mean(),gain=100*(1-scores[:,j].mean()/m.mean()),
              worse=(d>1.e-10).mean(),harm=(d>TOL+1.e-10).mean(),fail=fail[:,j].mean(),either=either.mean(),
              joint_low=ci.low,joint_high=ci.high,extra_positive=np.maximum(d,0).mean(),
              q99=np.quantile(d,.99),worst_one_percent=np.sort(d)[-60:].mean())
        print(name,*[round(float(row[k]),5) for k in ['mse','gain','worse','harm','fail','either','worst_one_percent']])
        rows.append(row)
    write('tradeoff',rows)
if __name__=='__main__':main()
