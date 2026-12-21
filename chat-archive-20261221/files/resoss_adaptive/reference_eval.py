"""Predeclared finite-control power and calibration comparisons. CPU, one thread."""
from common import np,time,ROOT,save,record
from calibrated_test import wilson,difference
from paired_stats import adjust
from scipy.stats import beta,binomtest
from threadpoolctl import threadpool_limits
from reference_score import CASES,load
import reference_test as rt
import math
import numba

RATIOS=(.25,1.,4.)
LIMIT=5000
DRAWS=999
FWER=.05

class Audit:
    def __init__(self):
        self.rows=[];self.archive={};self.diffs=[];self.mismatch=[];self.reuse=[]
        self.counter=0
    def next_seed(self):
        s=1120000000+10*self.counter
        self.counter+=1
        assert s<1125000000
        return s
    def add(self,case,env,n,m,signal,method,nums,den,mode,seed,threshold=''):
        uid='row_'+str(len(self.rows))
        assert den<65536 and nums.min()>=1 and nums.max()<=den
        self.archive[uid]=nums.astype(np.uint16)
        d=20*nums<=den
        p,l,h=wilson(d)
        self.rows.append(dict(uid=uid,case=case,env=env,n=n,m=m,r=m/n,
            measure='power' if signal else 'fpr',method=method,groups=len(d),
            k=int(d.sum()),rate=p,low=l,high=h,mode=mode,denominator=den,
            seed=seed if mode=='mc' else '',threshold=threshold))
        if env in ('stress_nom','nom_stress','var4') and method in ('mean','student'):
            self.mismatch.append(dict(uid=uid,case=case,env=env,n=n,m=m,r=m/n,method=method,
                groups=len(d),k=int(d.sum()),rate=p,low=l,high=h,
                p=binomtest(int(d.sum()),len(d),.05,alternative='greater').pvalue,primary=1,holm=''))
        return d
    def pair(self,case,n,a,b,ra,rb,u,v):
        self.diffs.append(dict(case=case,n=n,method=a,reference=b,r=ra,r_reference=rb,
                               **difference(u,v),primary=1,holm=''))
    def panel(self,case,env,signal,t,r):
        n=t.shape[1];m=r.shape[1]
        seed=self.next_seed()
        nums,den,_=rt._panel(t[:,:,0],r[:,:,0],DRAWS,LIMIT,seed,t[:,:,1],r[:,:,1])
        mode='exact' if math.comb(n+m,n)<=LIMIT else 'mc'
        result={}
        for j,method in enumerate(rt._METHODS):
            if method=='student' and min(n,m)<2:continue
            result[method]=self.add(case,env,n,m,signal,method,nums[:,j],den,mode,seed)
        if n==m:
            # Given the pooled sample, equal-arm studentization is monotone in the difference.
            assert (result['mean']==result['student']).all()
        return result
    def large(self,case,signal,t,r):
        G,n=t.shape[:2]
        assert len(r)==2048 and r.shape==t.shape
        z=np.sort(r[:,:,0].sum(1));threshold=z[-102]
        obs=t[:,:,0].sum(1)
        nums=1+len(r)-np.searchsorted(z,obs,side='left')
        d=self.add(case,'large',n,n*len(r),signal,'mean',nums,1+len(r),'rank','',threshold)
        assert (d==(obs>threshold)).all()
    def nominal(self,case,n0,b):
        p={}
        for n in (n0,n0//4):
            for signal in (0,1):
                t=b[signal][:,:n]
                self.large(case,signal,t,b[3][:,:n])
                for r in RATIOS:
                    q=self.panel(case,'nom',signal,t,b[2][:,:int(n*r)])
                    if signal and n==n0:
                        p[r]=q['mean']
                        for key in ('old','rank'):
                            self.pair(case,n,'mean',key,r,r,q['mean'],q[key])
        for r,s in ((4.,1.),(1.,.25)):
            self.pair(case,n0,'mean','mean',r,s,p[r],p[s])
    def stress(self,case,n,b):
        z=[a[:1024] for a in b]
        a=(1.+np.sqrt(7.))/2.
        var4=a*z[0]+(1.-a)*z[3]
        for r in RATIOS:
            m=int(n*r)
            for env,t,v,signal in (('stress',z[4],z[6],0),('stress',z[5],z[6],1),
                                    ('stress_nom',z[4],z[2],0),('nom_stress',z[0],z[6],0),
                                    ('var4',var4,z[2],0)):
                self.panel(case,env,signal,t,v[:,:m])
    def mix(self,case,n,b):
        c=n//4;d=n-c
        z=[a[:1024,:,0] for a in b]
        for signal in (0,1):
            u=z[signal+4][:,:d];v=z[signal][:,:c]
            w=z[6][:,:c];q=z[2][:,:d]
            for env,parts,counts in (('mix',(u,v,w,q),[(n,n)]),
                                     ('strat',(u,w,v,q),[(d,c),(c,d)])):
                seed=self.next_seed()
                nums,den,ways=rt._layer_panel(np.concatenate(parts,axis=1),counts,DRAWS,LIMIT,seed)
                assert ways>LIMIT
                self.add(case,env,n,n,signal,'mean',nums,den,'mc',seed)
    def repeat(self,case,n,b):
        x=b[0][:512,:,0]
        G=len(x);B=199
        for r in (1.,4.):
            m=int(n*r)
            for k in range(32):
                seed=self.next_seed()
                ctrl=b[2][k,:m,0]
                y=np.broadcast_to(ctrl,(G,m))
                nums,den,ways=rt._layer_panel(np.concatenate((x,y),axis=1),[(n,m)],B,LIMIT,seed)
                assert ways>LIMIT
                count=int((20*nums<=den).sum())
                low=beta.ppf(FWER/192,count,G-count+1) if count else 0.
                uid='reuse_'+str(len(self.reuse))
                self.archive[uid]=nums.astype(np.uint16)
                self.reuse.append(dict(uid=uid,case=case,n=n,r=r,m=m,panel=k,mean_ref=ctrl.mean(),
                    groups=G,k=count,rate=count/G,lower_joint=low,excess=low>.05,
                    denominator=den,seed=seed))
    def finish(self):
        assert adjust(self.diffs)==24 and adjust(self.mismatch)==54
        assert len(self.reuse)==192
        assert len(self.rows)==(4+12*4+15*4+4)*3-2
        assert len(self.archive)==len(self.rows)+192
        save('reference_results',self.rows)
        save('reference_effects',self.diffs)
        save('reference_mismatch',self.mismatch)
        save('reference_reuse',self.reuse)
        np.savez_compressed(ROOT/'reference_outcomes.npz',**self.archive)

def main():
    numba.set_num_threads(1)
    start=time.perf_counter()
    a=Audit()
    with threadpool_limits(limits=1):
        for i,(case,eps,lam,n) in enumerate(CASES):
            b=[load(i,j) for j in range(7)]
            for fn in (a.nominal,a.stress,a.mix,a.repeat):
                q=time.perf_counter()
                fn(case,n,b)
                print(case,fn.__name__,round(time.perf_counter()-q,2),flush=True)
            del b
    a.finish()
    elapsed=time.perf_counter()-start
    record('reference_eval',dict(seconds=elapsed,streams=a.counter,
           rows=len(a.rows),panels=len(a.reuse),paired=len(a.diffs),mismatch=len(a.mismatch)))
    print('Finished',round(elapsed,2),flush=True)

if __name__=='__main__':main()
