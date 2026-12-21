"""Select on new validation samples. The previous study is not a fresh test."""
from phasepilot import *
from collections import defaultdict
def lines(groups='ABCDGH',reps=6):
    rows=[]
    for k in groups:
        for r in range(reps):
            for n in BUDGET:
                path=f'phasepilot_val_{k}_{r}_{n}'
                if (ROOT/(path+'.csv')).exists():rows.extend(table(path))
    return rows
def analyse(groups='ABCDGH',reps=6):
    rows=lines(groups,reps)
    stats=[];choices=[]
    if not rows:return
    values=defaultdict(list)
    for v in rows:
        k,n=v['group'],int(v['n'])
        for group in (k,'main' if k in 'ABCD' else 'weak'):
            line=tuple([group,n,v['method'],int(v['em']),int(v['steps']),float(v['penalty']),float(v['shrink'])])
            values[line].append(float(v['gain']))
    best=defaultdict(list)
    for key,v in values.items():
        k,n,m,e,j,p,h=key
        row=dict(group=k,n=n,method=m,em=e,steps=j,penalty=p,shrink=h,gain=np.mean(v),
            std=np.std(v),N=len(v))
        stats.append(row)
        best[key[:4]].append(row)
    for key,v in best.items():
        i=max(v,key=lambda q:q['gain'])
        base=next(q['gain']for q in v if q['steps']==300 and q['penalty']==.2 and q['shrink']==1.)
        choices.append(dict(**i,base=base))
        if key[0]in ('main','weak'):
            print(*key,len(v),i['N'],'%d %.3g %.3g'%(i['steps'],i['penalty'],i['shrink']),
                      '%.4g -> %.4g'%(1000*base,1000*i['gain']))
    save('phasepilot_stats',stats)
    save('phasepilot_selection',choices)
    save('phasepilot_runs',rows)
    print('sample',len(rows), 'discard',max(float(q['mass'])for q in rows))
if __name__=='__main__':analyse()
