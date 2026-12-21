"""Finite path numerical checks independent of response labels."""
from rotorx_path import *
from rotorx_prior import bank
def verify():
    rng=np.random.default_rng(2300841001)
    rows=[]
    for m,gap in [(2,1),(3,4),(4,8)]:
        h=char(rng.normal(size=(3,H,2))*.7)
        f=char(rng.normal(size=3))
        N=1024
        ids=np.arange(3)
        terms=evaluate(h,f,m,gap,prior=(bank(.2,N),ids),N=N,limit=1.e6)
        null=finite(h,f,m,gap,0.,fold=ids,N=N,tolerance=0.)['mean']
        err=max(abs(null-terms['base']))
        if err>1.e-7:raise ArithmeticError(err)
        for kind,c in (('brown',1.),('brown',0.),('brown',-1.),('jitter',1.),('speed',1.)):
            step=1.e-7
            def pred(q):
                return finite(h,f,m,gap,q,fold=ids,kind=kind,c=c,N=N,tolerance=0.)['mean']
            right=(4.*pred(step)-pred(2.*step)-3.*null)/(2.*step)
            theory=combine(terms,kind,m,c)
            abs_err=abs(right-theory)
            rel=abs_err/(1.+abs(theory))
            rows.append(dict(m=m,gap=gap,kind=kind,c=c,step=step,base=err,absolute=abs_err.max(),
                      relative=rel.max(),magnitude=abs(theory).max()))
    print('displayed right derivative error',max(r['relative']for r in rows))
    if max(r['relative']for r in rows)>.001:raise ArithmeticError(max(rows,key=lambda r:r['relative']))
    write('path_tangent_check',rows)
def envelope():
    rng=np.random.default_rng(2300841002)
    rows=[]
    d=data('rotor4')
    idx=rng.choice(len(d['note']),12,replace=False)
    h=d['hist'][idx];f=d['ref'][idx,-1];fold=np.arange(len(idx))
    for kind,c,q in [('brown',1.,.0004),('brown',0.,.0004),('brown',-1.,.0004),('jitter',1.,.002)]:
        def calc(eps):return finite(h,f,4,8,q,kind=kind,c=c,N=1024,fold=fold,tolerance=eps)
        u=calc(0.)
        for eps in (1.e-3,1.e-7):
            v=calc(eps)
            lost=np.expm1(u['logmass']-v['logmass'])
            err=abs(u['mean']-v['mean'])
            assert np.all(err<=2.*v['bound']+1.e-9)and np.all(lost<=v['bound']+1.e-9)
            rows.append(dict(kind=kind,c=c,q=q,eps=eps,n=len(idx),N=1024,
                         error=err.max(),mass=lost.max(),bound=v['bound'].max(),active=v['count'].mean()))
    print('max envelope error',max(r['error']for r in rows))
    write('path_tail_check',rows)
if __name__=='__main__':verify();envelope()
