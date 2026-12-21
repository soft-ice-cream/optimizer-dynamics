"""Strictly causal FIR calibration with held-out past losses."""
from source import load,ROOT
from threadpoolctl import threadpool_limits
import json,csv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
H=256
P=64

def fit(x,y):
    x=np.ascontiguousarray(x)
    gram=x.T@x
    tap=np.linalg.solve(gram+.001*np.trace(gram)/P*np.eye(P),x.T@y)
    return tap,float(x[:,-1]@y)/(x[:,-1]@x[:,-1]+1e-14)

def predict(a,c):
    h=len(c)
    A=sliding_window_view(a,P)
    y=c[P-1:]
    n=len(y)
    cut=n-h//4
    t,s=fit(A[:cut],y[:cut])
    b=A[cut:n]@t
    d=A[cut:n,-1]*s-b
    e=y[cut:]-b
    g=float(np.clip((e@d)/(d@d+1e-14),0,1))
    g_safe=g
    for ee,dd in zip(np.split(e,4),np.split(d,4)):
        g_safe=min(g_safe,max(0.,float(2*(ee@dd)/(dd@dd+1.e-14))))
        assert np.sum((ee-g_safe*dd)**2)<=ee@ee+1.e-9
    g_pick=float(np.sum((e-d)**2)<e@e)
    t,s=fit(A[:n],y)
    fir,scalar=A[n:]@t,A[n:,-1]*s
    return dict(fir=fir,scalar=scalar,blend=fir+g*(scalar-fir),protected=fir+g_safe*(scalar-fir),
               pick=fir+g_pick*(scalar-fir)),dict(g=g,g_safe=g_safe,pick=g_pick)

def run():
    raw=load()
    rows=[]
    mx=0.
    for trial,(A,C) in raw.items():
        for i,(a,c) in enumerate(zip(A,C)):
            for h in (256,1024,4096):
                end=(108000 if trial<=12 else 6000)+i*(4096+H)+4096
                aa=a[-h-H:]
                cc=c[-h-H:-H]
                y=c[-H:]
                est,gate=predict(aa,cc)
                for t in (1,32,128):
                    short,g=predict(aa[:h+t],cc)
                    assert g==gate
                    for name,v in est.items():mx=max(mx, np.max(np.abs(v[:t]-short[name])).item())
                for method,v in est.items():
                    rows.append(dict(trial=trial,offset=end,history=h,method=method,
                                  target=y@y,error=np.sum((y-v)**2),flip=np.sum((y+v)**2),
                                  estimate=v@v,**gate))
    assert mx<1e-9
    with (ROOT/'segments.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    summary=dict(max_prefix_change=mx)
    for h in (256,1024,4096):
        res=[]
        for t in raw:
            cell=dict(trial=t)
            for m in est:
                sub=[r for r in rows if r['history']==h and r['trial']==t and r['method']==m]
                total=lambda k:sum(r[k] for r in sub)
                assert abs(total('error')+total('flip')-2*(total('target')+total('estimate')))<1e-8
                cell[m]=total('error')/total('target')
                cell[m+'_flip']=total('flip')/total('target')
            cell['weight']=total('g')/len(sub)
            cell['conservative']=total('g_safe')/len(sub)
            res.append(cell)
        stats=dict(by_trial=res)
        for key,items in [('old_tail',res[:4]),('new_trials',res[4:]),('all_trials',res)]:
            avg={name:float(np.mean([d[name] for d in items])) for name in items[0] if name!='trial'}
            for m in ('blend','protected','pick'):
                avg[m+'_gain']=100*(1.-avg[m]/avg['fir'])
            for m in est:avg[m+'_half']=.5*(avg[m]+avg[m+'_flip'])
            stats[key]=avg
            print(h,key,*[f'{m}={avg[m]:.5f}' for m in ['fir','scalar','blend','protected','pick','blend_gain','protected_gain']])
        summary[h]=stats
    (ROOT/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
