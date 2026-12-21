"""Test the variance law on paired simulator replays. No curve is fitted."""
from quotient_finite import *

def law(rho):
    a=1./(1.+rho*rho)
    k=4.*a+a*a
    return dict(raw=9.+k,plain=5.-k,project=k,curve=np.zeros_like(k))
def summarise(m):
    raw=table('quotient_finite_'+str(m))
    rows=[]
    for j,d in enumerate(designs(m)):
        s=3700000000+m*500000+10000*j
        r={u['method']:u for u in raw if int(u['K'])==d.K and float(u['clock'])==d.nu and float(u['heat'])==d.heat}
        assert len(r)==13
        n=int(r['raw']['n'])
        z,t=conditions(n,s)
        chunks=[]
        for l in range(0,n,128):
            g,a=input_data(z[l:l+128],t[l:l+128],d)
            h=speed(a,d,True)
            chunks.append(np.sqrt(inner(h,h)))
        rho=np.concatenate(chunks)
        assert abs(np.median(rho)-float(r['raw']['rho']))<1.e-7
        pred=law(rho)
        for base,v in pred.items():
            for tag in (['']if base=='raw' else ['full','micro','microphase']):
                key=base+'_'+tag if tag else base
                b=r[key]
                y=float(b['variance']);se=float(b['sd'])
                rows.append(dict(m=m,j=j,K=d.K,nu=d.nu,heat=d.heat,n=n,method=key,kind=base,
                    rho=np.median(rho),expected=v.mean(),actual=y,se=se,error=y-v.mean(),
                    difference_se=(y-v.mean())/max(se,1.e-14),ratio=float(b['relative'])))
        print(m,j,d.K,round(d.nu,5),*['%.5g'%q['expected']for q in rows[-10:] if q['method']=='raw'or q['method'].endswith('_microphase')],flush=True)
    save(f'quotient_limits_{m}',rows)
    return rows
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):summarise(m)
