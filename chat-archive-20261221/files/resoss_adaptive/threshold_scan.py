"""Descriptive sweep only. No threshold selected from outcomes."""
from threshold_risk import POLS,METHODS
from mixed_report import *
from scipy.special import expit
def scan():
    u=load_b_models()
    old={(a['group'],int(a['r']),a['name']):a for a in table('threshold_runs')}
    t=np.arange(1,100)/100.
    total={}
    for r in range(20):
        for g in C_KEYS:
            a=load(c_path(g,r));validate(a,g,r)
            ref=a['ref']
            c=expit(ref[:,1]-ref[:,0])
            y=a['position'].astype(bool)
            right=(c[:,None]>t)==y[:,None]
            for p in POLS:
                h=[c_assign(a,u,None,p,j)for j in range(n_init(p))]
                for k in METHODS:
                    name=p+'_'+k
                    s=np.stack([candidate(a,name,i)for i in h])
                    q=expit(s[:,:,1]-s[:,:,0])
                    yes=q[:,:,None]>t
                    hit=yes==y[:,None]
                    bad=(~hit)&right
                    gain=hit&(~right)
                    harm0=(bad&(~y[:,None])).mean((0,1))
                    harm1=(bad&y[:,None]).mean((0,1))
                    gain0=(gain&(~y[:,None])).mean((0,1))
                    gain1=(gain&y[:,None]).mean((0,1))
                    risk=harm0*t+harm1*(1.-t)
                    benefit=gain0*t+gain1*(1.-t)
                    cur=dict(worse=harm0+harm1,better=gain0+gain1,damage=risk,
                             benefit=benefit,net=risk-benefit,accuracy=hit.mean((0,1)),
                             ref_accuracy=right.mean(0))
                    np.testing.assert_allclose(cur['accuracy']-cur['ref_accuracy'],cur['better']-cur['worse'],atol=1.e-14)
                    for j in (50,90):
                        assert abs(cur['worse'][j-1]-float(old[g,r,name]['worse'+str(j)]))<1.e-13
                        assert abs(cur['worse'][j-1]+cur['better'][j-1]-float(old[g,r,name]['change'+str(j)]))<1.e-13
                    total[g,r,name]=cur
    rows=[]
    for label,groups in [('main',C_KEYS),('drop_C2',('C1','C3','C4'))]+[(g,(g,))for g in C_KEYS]:
        for p in POLS:
            for k in METHODS:
                name=p+'_'+k
                v=[total[g,r,name]for g in groups for r in range(20)]
                z={f:np.stack([u[f]for u in v]).mean(0)for f in v[0]}
                for j in range(99):
                    rows.append(dict(group=label,name=name,t=j+1,**{f:a[j]for f,a in z.items()}))
    assert len(rows)==3564
    save('threshold_scan',rows)
    for a in rows:
        if a['group']=='main' and a['t']in (50,75,90)and a['name'].endswith('hybrid'):print(a)
if __name__=='__main__':scan()
