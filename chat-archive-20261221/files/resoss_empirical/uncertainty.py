"""Exploratory paired bootstrap over both calibration and test records, frozen networks."""
from score import *
def main():
    c=stats('cal')
    t=stats('test')
    rng=np.random.default_rng(847153)
    rows=[]
    for seed in SEEDS:
        draws=[]
        for _ in range(40):
            i=rng.integers(0,1200,size=(100,1200))
            j=rng.integers(0,6000,size=(100,6000))
            vals=[]
            for m in ['mse','tail']:
                k=m+str(seed)
                g=np.partition(cap(c[k])[i],47,axis=1)[:,47,None]
                A,B,R=t[k].T[:3]
                inc=g*(g*A[j]-2*B[j])
                vals.append([(inc+R[j]).mean(1),(inc>TOL).mean(1),
                             np.partition(inc,-60,axis=1)[:,-60:].mean(1)])
            draws.append(np.column_stack([100*(1-vals[1][0]/vals[0][0]),100*(vals[1][1]-vals[0][1]),
                                          vals[1][2]-vals[0][2]]))
        z=np.vstack(draws)
        for m,v in zip(['relative_mse_gain_pct','violation_gap_pp','worst1_gap'],z.T):
            lo,med,hi=np.percentile(v,[2.5,50,97.5])
            rows.append(dict(seed=seed,metric=m,lo=lo,median=med,hi=hi))
            print(seed,m,np.round([lo,med,hi],4))
    write('bootstrap',rows)
if __name__=='__main__':main()
