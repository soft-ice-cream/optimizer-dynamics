"""Read-only checks of the post hoc threshold summaries; --write also saves intervals.

No learner or simulator is imported. Paired resampling is by design block, not by
conditional outcome or by MLP initialization.
"""
from audit import unique,near,matrix,family,require,read,D
import numpy as np
import csv,sys
def run(write=False):
    data=unique('threshold_runs','group r name')
    means=unique('threshold_means','group name')
    tilt=unique('tilt_runs','group r name')
    mixed=unique('mixed_runs','group r name')
    require(len(data)==480 and len(means)==12,'shape')
    sets={'main':('C1','C2','C3','C4'),'drop_C2':('C1','C3','C4')}
    def v(g,n,k):return matrix(data,sets[g],n,k).mean(0)
    for (g,r,n),line in data.items():
        z={k:float(q)for k,q in line.items()if k not in ('group','r','name')}
        near(z['damage']-z['benefit'],z['net'],'net')
        near(z['worse']+z['better'],z['disagree'],'frequency')
        require(0<=z['damage']<=z['worse'] and 0<=z['benefit']<=z['better'],'range')
        require(z['disagree']**2/2<=z['refcost']+1.e-16<=z['disagree']/2+2.e-16,'quadratic')
        require(z['high_damage']*.25<=z['damage']+1.e-15,'tail lower')
        require(z['damage']<=.25*z['worse']+.75*z['high_damage']+1.e-15,'tail upper')
        pol,kind=n.split('_')
        base=mixed[g,r,n]if kind=='hybrid'else tilt[g,r,pol]
        near(base['posterior'],z['disagree'],'absolute posterior')
        near(base['changed'],z['change50'],'accuracy boundary')
        if kind=='hybrid':
            near(float(mixed[g,r,'exact']['neg_brier'])-float(base['neg_brier']),2*z['net'],'Brier')
    for (g,n),a in means.items():
        for k in a:
            if k not in ('group','name','severity','ref_severity'):
                near(a[k],v(g,n,k).mean(),('means',g,n,k))
        near(a['severity'],float(a['damage'])/float(a['worse']),'ratio')
        near(a['ref_severity'],float(a['refcost'])/float(a['disagree']),'ratio')
    def delta(a):
        f=lambda name:v(a['group'],name,a['metric'])
        return f(a['second'])-f(a['first'])
    family('threshold_tests',56,delta)
    weights=np.random.default_rng(442521).multinomial(20,np.full(20,.05),size=50000)/20
    out=[]
    for g in sets:
        for method in ('hybrid','tilt'):
            one='field_'+method
            for policy in ('real','tree'):
                two=policy+'_'+method
                def risk(n):
                    d=v(g,n,'damage')
                    w=v(g,n,'worse')
                    require(w.min()>0,'undefined ratio')
                    return d.mean()/w.mean(),(weights@d)/(weights@w)
                x,xs=risk(one);y,ys=risk(two)
                lo,hi=np.quantile(ys-xs,[.025,.975])
                a=dict(group=g,first=one,second=two,first_ratio=x,second_ratio=y,
                       delta=y-x,lo=lo,hi=hi)
                out.append(a)
                print(g,one,two,'improvement %.6f interval [%.6f, %.6f]'%(y-x,lo,hi))
    if write:
        with (D/'threshold_severity.csv').open('x',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]))
            w.writeheader();w.writerows(out)
    else:
        stored=read('threshold_severity')
        require(len(stored)==len(out),'ratios')
        for a,b in zip(stored,out):
            for k in b:
                if isinstance(b[k],str):require(a[k]==b[k],k)
                else:near(a[k],b[k],k)
    print('PASS threshold risk checks')
if __name__=='__main__':run('--write' in sys.argv)
