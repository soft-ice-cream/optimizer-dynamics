"""Exploratory, matched single-versus-multi contrasts from grouped CSVs."""
from rotorx_rate_report import *
PAIRS=(('base','uniform'),('prior','base'),('brown','uniform_rate'),('jitter','uniform_white_rate'))
def cells(source):
    rows=read(source+'_groups')
    out={(int(r['m']),r['key'],r['group']):float(r['mean'])for r in rows}
    if len(out)!=len(rows):raise ArithmeticError(source)
    return out
def analyze(tag):
    a=cells('multi_'+tag)
    b=cells('path_'+tag)
    g=np.array(sorted(set(k[-1]for k in a)))
    assert set(g)==set(k[-1]for k in b)and len(g)==(12 if tag in SUBSET else 24)
    rows=[]
    for m in (2,3,4):
        for k,j in PAIRS:
            x=np.array([a[m,k,i]for i in g])
            y=np.array([b[m,j,i]for i in g])
            v=y-x
            lo,hi=confidence(v)
            rows.append(dict(tag=tag,m=m,key=k,other=j,mean=x.mean(),alt=y.mean(),delta=v.mean(),
                   percent=100.*v.mean()/y.mean(),wins=(v>0).sum(),groups=len(g),lo=lo,hi=hi,
                   p=exact(v),holm='',**boot(g,v)))
    holm(rows)
    write(f'multi_{tag}_information',rows)
    if tag=='wide':
        for r in rows:
            print(r['m'],r['key'],round(r['delta'],6),round(r['percent'],3),r['wins'],round(r['holm'],5))
if __name__=='__main__':
    for tag in GAPS:
        if tag!='far':analyze(tag)
