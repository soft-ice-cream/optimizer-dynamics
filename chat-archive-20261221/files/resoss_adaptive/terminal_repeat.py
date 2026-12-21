"""Post-hoc sensitivity to exact conditioning of the two invisible innovations."""
from efficiency_fit import *
from scipy.stats import ttest_1samp
def labelpath(m,u):return CACHE/f'blind_{m}_{u}.npz'
def newmodel(m,u):return ROOT/'terminal_models'/f'blind_{m}_{u}.npz'
def prepare():
    import efficiency_data as ed
    from efficiency_audit_tail import zero_tail
    for m,u in CASES:
        if labelpath(m,u).exists():continue
        x=read_data(src(m,u))
        rows=[]
        for j in range(0,N,256):
            s=seed(m,u)+j//256
            tr=ed.draws(256,12,m,s)
            obs,key=ed.simulate(zero_tail(tr),m,x['theta'][j:j+256],'extra',x['jac'][j:j+256])
            y=ed.pr.features(obs,m)
            assert all(np.max(abs(y[k]-x['y'][k][j:j+256]))<1.e-7 for k in y)
            rows.append((key['label_local'],key['force_clock']))
        dump(labelpath(m,u),dict(label_local=np.concatenate([a for a,b in rows]),force_clock=np.concatenate([b for a,b in rows])))
        print(m,u,flush=True)
def train():
    import torch
    torch.set_num_threads(1)
    for m,u in CASES:
        if newmodel(m,u).exists():continue
        x=read_data(src(m,u))
        x.update(load(labelpath(m,u)))
        cfg=algorithm(x,residual(),seed(m,u)+5000)
        dump(newmodel(m,u),cfg)
        print(m,u,flush=True)
def report():
    rows=[]
    for m,u in CASES:
        x=read_data(src(m,u))
        d=load(labelpath(m,u))
        test=read_data(src(m,u),'test')
        new=load(newmodel(m,u));old=load(models(m,u))['local']
        a=rn.evaluate(test,new,nodes=48,details=True)
        b=rn.evaluate(test,old,nodes=48,details=True)
        check=load(scores(m,u))
        assert abs(b[:,0].mean()-check['stat'][0,0])<1.e-10
        def score(g):return g['force_clock']/x['jac'][:N]
        vals=dict(m=m,u=u,raw=np.mean(score(x)**2),exact=np.mean(score(d)**2),
              delta=np.mean((score(x)-score(d))**2),exact_gain=a[:,0].mean(),old_gain=b[:,0].mean(),
              log_gap=(a[:,0]-b[:,0]).mean(),mse_gap=np.mean((a[:,2]-test['theta'])**2-(b[:,2]-test['theta'])**2))
        for j in (0,1):
            vals['label_sq_'+str(j)]=np.mean((d['label_local'][:,j]-x['label_local'][:,j])**2)
        rows.append(vals)
    save('terminal_repeat',rows)
    out=[]
    for m in (1,2,3):
        for key in list(rows[0])[2:]:
            x=np.array([v[key]for v in rows if v['m']==m])
            mu,lo,hi=ci(x)
            out.append(dict(m=m,key=key,mid=mu,lo=lo,hi=hi,plus=int((x>0.).sum()),p=ttest_1samp(x,0.).pvalue))
            if key in ('log_gap','mse_gap','delta'):print(out[-1])
    save('terminal_summary',out)
if __name__=='__main__':{'prepare':prepare,'train':train,'report':report}[sys.argv[1]]()
