"""Independent weight-only check after a batch sign-test discrepancy."""
from common import np,save
from scipy.stats import binomtest,ttest_1samp,skew
from period_core import draws
import ends_feedback as feedback
from posterior_gate import AMP

def run():
    n=128;batch=64;rounds=128;seed=3008500000
    chunks=[]
    for k in range(rounds):
        d=draws(n*batch,12,3,seed+k)
        a=feedback.prep(d,3,1./12.)
        jp=feedback.initial(a,AMP)[1]
        jn=feedback.initial(a,-AMP)[1]
        M=.5*(np.exp(jp)+np.exp(jn))
        chunks.append(M.reshape(batch,n)-1.)
    values=np.concatenate(chunks)
    b=values.mean(1)
    npos=int(sum(b>0.))
    row=dict(m=3,K=12,c=1.,seed=seed,seeds=rounds,n=n,batches=len(b),
             mean=b.mean(),se=b.std(ddof=1)/np.sqrt(len(b)),p_mean=ttest_1samp(b,0.).pvalue,
             positive=npos,prob_positive=npos/len(b),p_sign=binomtest(npos,len(b)).pvalue,
             median=np.median(b),skew_batch=skew(b),skew_single=skew(values.ravel()))
    save('ends_geo_bound_weight_audit',[row]);print(row)
if __name__=='__main__':run()
