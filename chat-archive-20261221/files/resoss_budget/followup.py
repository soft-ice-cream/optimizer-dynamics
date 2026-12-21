"""Secondary summaries with the same paired resamples for the ratio to each baseline."""
from experiment import *
def run():
    reps=load('repeat');out=[]
    for tr in [0,1]:
        def sec(m):return float(next(r['median'] for r in reps if int(r['stress'])==tr and r['method']==m))
        with np.load(OUT/f'repeat{tr}.npz') as data:
            size=len(data['avg'])
            idx=np.random.default_rng(5155502).multinomial(size,np.ones(size)/size,3000)
            def boot(m):
                x=data[m];x-=x.mean(0)
                q=x@x.T
                return np.trace(q)*sec(m),sec(m)*(idx@np.diag(q)-((idx@q)*idx).sum(1)/size)
            a,b=boot('avg')
            for m in data.files:
                if m=='avg':continue
                c,d=boot(m);lo,hi=np.quantile(b/d,[.025,.975])
                out.append(dict(stress=tr,reference=m,ratio=a/c,lo=lo,hi=hi))
    save('ratios',out)
    s=load('scaling');tab=[]
    for active in ['0','1']:
        for method in dict.fromkeys(q['mode'] for q in s):
            eps=sorted({float(q['eps']) for q in s})
            v=[]
            for e in eps:
                sub=[q for q in s if q['mode']==method and q['coupled']==active and float(q['eps'])==e]
                v.append([np.average([float(q[k]) for q in sub],weights=[int(q['n']) for q in sub]) for k in ('gap','history')])
            v=np.array(v)
            a,b=np.polyfit(np.log(eps[:3]),np.log(np.maximum(1.e-100,v[:3])),1)[0]
            tab.append(dict(mode=method,nonlinear=active,smallest_gap=v[0,0],nominal_gap=v[-1,0],
                  history_nominal=v[-1,1],slope_gap=a,slope_history=b if method!='true' else ''))
    save('slopes',tab)
if __name__=='__main__':run()
