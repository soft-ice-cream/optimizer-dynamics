from train import *
RULES=['uniform','norm','full','diag','random']
def main():
    raw=load('random_cov')
    assert len(raw)==36
    detail=[];table=[]
    for a in raw:
        task,r,t=[int(a[k])for k in ('task','r','t')]
        h=f'{task}_{r}_{t}.npz'
        with np.load(OUT/('pair_'+h))as z:
            means={name:z[name].mean(0)for name in RULES}
            for k,val in means.items():
                d=val-means['random']
                detail.append(dict(task=task,r=r,t=t,baseline=k,actual_mean=val.mean(),actual_gain=d.mean(),
                      se=d.std(ddof=1)/np.sqrt(len(d)),pred_gain=float(a[k])-float(a['random'])))
    for task in range(3):
        q=[a for a in raw if int(a['task'])==task]
        def col(name):return np.array([float(a[name])for a in q])
        print(DSETS[task],'off, rotation, slow, rel reduc. vs norm,full,diag',
             *[round(col(name).mean(),7)for name in ('offdiag','rot_cross','slow_cross')],
             *[round(np.mean(col(name)/(1+col(name))),7)for name in ('chi_norm','chi_full','chi_diag')])
        for k in RULES:
            v=[a for a in detail if a['baseline']==k and a['task']==task]
            agg=dict(task=task,baseline=k,
              **{a:np.mean([z[a]for z in v])for a in ('pred_gain','actual_mean','actual_gain')},
              conditional_se=np.linalg.norm([z['se']for z in v])/len(v))
            table.append(agg)
            print(k,*[round(a,8)for a in list(agg.values())[2:]])
    save('future_gains',table);save('future_raw',detail)
if __name__=='__main__':main()
