"""Secondary comparison. Same 32-8-16 tanh bottleneck after each representation."""
from features import *
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
def train(x,y,n,s):
    X=standard(x,n)
    mu=y[:n].mean(0);sd=y[:n].std(0)
    m=MLPRegressor(hidden_layer_sizes=(32,8,16),activation='tanh',random_state=s,
            batch_size=min(128,n//2),early_stopping=True,validation_fraction=.2,
            max_iter=300,learning_rate_init=.005,alpha=.003,n_iter_no_change=16)
    with warnings.catch_warnings(record=True)as log:
        warnings.simplefilter('always',ConvergenceWarning)
        m.fit(X[:n],(y[:n]-mu)/sd)
    assert all(issubclass(q.category,ConvergenceWarning)for q in log)
    return m.predict(X[n:])*sd+mu,m.n_iter_,len(log)
def run(w,total):
    rows=[];t=time.perf_counter()
    for r in range(w,R,total):
        for case in CASES:
            z,perm,peak=batch(case,r)
            for n in (64,1024):
                for lag in (1,3):
                    a,b,y=dataset(z,n,lag)
                    features,_=representation(a,b,y[:n],n)
                    for name in ('actions','history','raw','flow','generic','full','flow2','flowhist'):
                        x=features[name]
                        init=220350000+50000*r+1000*CASES.index(case)+100*lag+n
                        yh,steps,warn=train(x,y,n,init)
                        err=(yh-y[n:])**2
                        assert np.isfinite(err).all()
                        rows.append(dict(case=case,r=r,n=n,lag=lag,name=name,width=x.shape[1],
                                         mse=err.mean(),source=err[:,perm==0].mean(),
                                         steps=steps,warn=warn,init=init))
        print(r,round(time.perf_counter()-t,1),flush=True)
    put('net_part'+str(w),rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
