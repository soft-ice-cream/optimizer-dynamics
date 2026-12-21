"""Exploratory equal-step, short-fit and low-cost comparisons on existing predictions."""
from twogain_report import check_family
from common import *
from duo_report import contrast
def report():
    rows=table('twogain_runs')
    keys=list(dict.fromkeys(x['key']for x in rows))
    out=[]
    ref=['rb8short','rb8','hard8','hard8long','linRB8','linH8','linear','linearH','approx','fullshort']
    for m in (1,2,3):
        for metric,sign in [('gain',1.),('direction',-1.),('mse',-1.),('acc',1.),('auc',1.)]:
            def value(k):
                d=[z for z in rows if z['key']==k and int(z['m'])==m]
                assert sorted(int(z['u']) for z in d)==list(range(24))
                return np.array([float(z[metric])for z in sorted(d,key=lambda z:int(z['u']))])
            for name in ('light4','light4short'):
                a=value(name)
                for other in ref:
                    b=value(other)
                    q=contrast(sign*(a-b))
                    out.append(dict(m=m,key=name,other=other,metric=metric,family='posthoc',primary=0,**q))
    for k in ('gain','direction','mse','acc','auc'):
        check_family(out,'posthoc',k,60)
    for r in out:r['primary']=0
    save('twogain_posthoc',out)
    for k in ('light4','light4short'):
        for a in ref:
            print(k,a,*['%+.5f%s'%(x['delta'],'*'if x['holm']<.05 else '')for x in out if x['key']==k and x['other']==a and x['metric']=='gain'])
if __name__=='__main__':report()
