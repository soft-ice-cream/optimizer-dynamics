"""Find observable higher powers when the first derivative cannot survive."""
from rotorx_improper import *
from math import comb

def power(m,h,order=1,mode='arbitrary',degree=2):
    if degree not in (1,2,3,4):raise ValueError('degree')
    r=max(2,degree)
    base=layout(m,h,mode,order)
    lag=r*m;second=r*order
    if h<lag+second+1+int(mode!='point'):raise ValueError('length')
    f=np.zeros_like(base['f'])
    for o in range(degree+1):
        d=(-second-1 if o==0 else 1 if o==second else o-second)
        g=physical_group(lag,second,d,m,mode,order)
        if g[1]!=o:raise ArithmeticError('overlap')
        f[base['groups'].index((lag,*g))]=(-1)**(degree-o)*comb(degree,o)
    return dict(base,f=f)
def table():
    rows=[]
    for m in (2,3,4):
        for degree in (1,2,3):
            h=max(12,max(2,degree)*(m+1)+2)
            for mode in ('point','arbitrary','window'):
                panel=power(m,h,mode=mode,degree=degree)
                o=obstruction(panel)
                for mem in (-1,h-1):
                    info,u=solve(panel,mem)
                    if info['ok']:
                        if abs(o@u-float(degree==1))>1.e-7:raise ArithmeticError('derivative')
                    rows.append(dict(m=m,degree=degree,H=h,mode=mode,memory=mem,**info))
                print(m,h,mode,degree,'proper',round(rows[-2]['R'],5),'general',
                      (round(info['R'],5)if info['ok']else'no'),info['residual'],flush=True)
            layout.cache_clear()
    write('improper_degree',rows)
if __name__=='__main__':table()
