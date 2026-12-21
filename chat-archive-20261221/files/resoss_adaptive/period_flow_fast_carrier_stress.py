"""Stress-only carrier comparisons under deliberately shifted initial amplitudes."""
from common import np,save
from period_flow_fast_bounded import parts
from period_flow_fast_carrier import directions
from posterior_gate import coupling
from period_core import draws

def stress():
    rows=[]
    for m in (1,2,3):
        for j,setting in enumerate(('standard','one_tail','two_tails')):
            bag=[]
            origin=1458500000+100000*m+10000*j
            for k in range(64):
                seed=origin+k
                d=draws(256,12,m,seed)
                gen=np.random.default_rng(seed+500)
                t,r=coupling(gen.normal(size=256))
                if j:
                    d[0][:,:j]=gen.choice([-1.,1.],(256,j))*gen.uniform(4.01,5.3,(256,j))
                y,raw,heat,C,peak=parts(d,m,t)
                if j and not np.all(peak>4.):raise ArithmeticError('Expected saturated initial state')
                fixed=directions(d,m,y,bounded=False)
                tail=directions(d,m,y,bounded=True)
                def term(d):return np.einsum('nkl,nkl->n',C,d)
                v=term(fixed[...,0])
                w=term(tail[...,0])
                p=term(tail[...,1])
                bag.append(r[:,None]*np.column_stack([raw,heat,heat+v,heat+w,heat+.5*p,heat+p]))
            x=np.concatenate(bag)
            b=x[:,2]
            a=b*b
            for k,name in enumerate(('raw','heat','smooth','bounded','half_momentum','momentum')):
                q=x[:,k];s=q*q;delta=q-b
                ratio=s.sum()/a.sum()
                se=(s-ratio*a).std(ddof=1)/np.sqrt(len(b))/a.mean()
                rows.append(dict(m=m,setting=setting,method=name,n=len(b),seed=origin,
                         ratio=ratio,se=se,second=s.mean(),peak=abs(q).max(),max_share=s.max()/s.sum(),
                         mean_diff=delta.mean(),se_diff=delta.std(ddof=1)/np.sqrt(len(delta))))
            print(m,setting,[(r['method'],round(float(r['ratio']),4),round(float(r['se']),4))
                for r in rows if r['m']==m and r['setting']==setting],flush=True)
            save('period_global_flow_carrier_stress',rows)
if __name__=='__main__':stress()
