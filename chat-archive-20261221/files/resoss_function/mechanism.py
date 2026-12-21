from spectrum import *
def main():
    rows=[];summ=[];ratios=[]
    for s in load('spectrum'):
        task,r,t=[int(s[k])for k in ('task','r','t')]
        key=f'{task}_{r}_{t}.npz'
        with np.load(OUT/('outcome_'+key))as z:
            base=z['base'][:,0]
            with np.load(OUT/('s_'+key))as ck:
                U,V=ck['U'],ck['V']
            (x,y),_,_=split(task,r)
            orig=score(task,forward(task,x,y,U,V)[1],y)[0]
            for name in PROPOSALS:
                exact=float(s[name])
                a=z[name].mean(0)
                b=z['tan_'+name].mean(0)
                cv=a-b+exact
                drift=z['drift_'+name].mean(1)
                vals=dict(task=task,r=r,t=t,name=name,analytic=exact,
                    empirical=a.mean(),empirical_se=a.std(ddof=1)/np.sqrt(len(a)),coupled=cv.mean(),
                    coupled_se=cv.std(ddof=1)/np.sqrt(len(a)),tan_mc=b.mean(),
                    rms_mismatch=np.sqrt(((a-b)**2).mean()),base_mean=base.mean(),
                    deterministic_diff=np.abs(z['ref'][:,0]+orig-base).mean(),
                    **{f'drift{j}':np.sqrt(u/v)for j,(u,v)in zip([1,4,16],drift)})
                rows.append(vals)
            for ref in ('uniform','norm','finite','phaseFull'):
                beta=float(s[ref])-float(s['winFull'])
                real=(z[ref]-z['winFull']).mean(0)
                ct=real-(z['tan_'+ref]-z['tan_winFull']).mean(0)+beta
                ratios.append(dict(task=task,r=r,t=t,reference=ref,formula=beta,direct=real.mean(),cv=ct.mean(),se=ct.std(ddof=1)/np.sqrt(len(ct))))
    for task in range(3):
        print('task',task)
        for name in PROPOSALS:
            q=[v for v in rows if v['task']==task and v['name']==name]
            assert len(q)==12
            a={k:np.mean([v[k]for v in q]) for k in q[0]if k not in ('task','r','t','name')}
            summ.append(dict(task=task,name=name,**a))
            print(name,*[round(a[k],7)for k in ('analytic','empirical','coupled')])
            if name=='uniform':print('drifts',*[round(a[k],5)for k in ('drift1','drift4','drift16')])
        for name in ('uniform','norm','finite','phaseFull'):
            q=[v for v in ratios if v['task']==task and v['reference']==name]
            print('versus',name,*[round(np.mean([v[k]for v in q]),8)for k in ('formula','direct','cv')],
                  'conditional MC SE',round(np.sqrt(np.sum([v['se']**2 for v in q]))/len(q),8))
    save('replays',rows);save('replay_means',summ);save('replay_gains',ratios)
if __name__=='__main__':main()
