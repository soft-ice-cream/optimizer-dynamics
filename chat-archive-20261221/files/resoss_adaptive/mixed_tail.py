"""After seeing the outlier, check an 11/21/161-only decision space. Post hoc."""
from mixed_report import *
def costs(X,h):
    z=teach_inputs({'X':X},'field')
    v=np.maximum(run_net(z,h),0.)**(1./float(h['power']))
    return np.column_stack([v,np.zeros(len(z))])
def diagnostic():
    rows=[];trace=[];means=[]
    models=load_b_models()['net','field']
    targets=('B','C')
    for mode in targets:
        groups=B_KEYS if mode=='B'else C_KEYS
        for k in groups:
            for r in range(20):
                a=load(B_file(k,r)if mode=='B'else c_path(k,r))
                modes=list(a['methods']);i=np.arange(BATCH)[:,None];col=np.arange(2)[None,:]
                block=[]
                for j,h in enumerate(models):
                    g=[costs(a['X'][:,c],h)for c in (0,1)]
                    for policy,tiers in [('five',np.arange(5)),('three',np.array([0,1,4]))]:
                        levels=np.column_stack([tiers[optimal(v[:,tiers],UNIT[tiers],BATCH)[0]]for v in g])
                        assert (LEVELS[levels].sum(0)==10752).all()
                        method=np.where(levels==0,modes.index('risk'),modes.index('uniform'))
                        err=a['err'][i,col,method,levels]
                        v=a['ref']+err
                        z=row_metrics(np.stack([a['ref'],v]),a['position'])
                        block.append(dict(policy=policy,density=z['density'][1].mean(),posterior=z['posterior'][1].mean(),
                              truth=z['truth'][1].mean(),accuracy=z['accuracy'][1].mean(),
                              maximum=abs(err).max(),maxpost=z['posterior'][1].max(),high=(abs(err)>.01).mean(),
                              big=(abs(err)>.1).mean(),p01=(z['posterior'][1]>.01).mean(),n161=(levels==4).sum()))
                        if k=='C2'and r==2:
                            pick=101
                            trace.append(dict(group=k,r=r,row=pick,init=j,policy=policy,true_position=a['position'][pick],
                              n0=LEVELS[levels[pick,0]],n1=LEVELS[levels[pick,1]],err0=err[pick,0],err1=err[pick,1],
                              ref0=a['ref'][pick,0],ref1=a['ref'][pick,1],post=z['posterior'][1,pick],sat=a['peak'][pick],
                              **{f'fixed_{u}':a['err'][pick,1,modes.index('risk' if n==0 else 'uniform'),n]for n,u in enumerate(LEVELS)}))
                for policy in ('five','three'):
                    q=[b for b in block if b['policy']==policy]
                    rows.append(dict(group=k,r=r,policy=policy,**{f:(max if f.startswith('max')else np.mean)([u[f]for u in q])
                           for f in q[0]if f!='policy'}))
    save('mixed_tail_runs',rows);save('mixed_tail_case',trace)
    for group in ['B','C']+list(B_KEYS)+list(C_KEYS):
        for policy in ('five','three'):
            x=[a for a in rows if a['policy']==policy and (a['group']==group if len(group)==2 else a['group'].startswith(group)and a['group']!='B5')]
            means.append(dict(group=group,policy=policy,**{f:(max if f.startswith('max')else np.mean)([b[f]for b in x])
                 for f in x[0]if f not in ('group','policy','r')}))
    save('mixed_tail_means',means)
    for x in means[:4]:print(x)
    orig={(u['group'],int(u['r'])):u for u in table('mixed_runs')if u['name']=='field_hybrid'}
    for a in rows:
        if a['group'].startswith('C')and a['policy']=='five':
            b=orig[a['group'],a['r']]
            assert abs(a['density']-float(b['density']))<1.e-10 and abs(a['posterior']-float(b['posterior']))<1.e-10
if __name__=='__main__':diagnostic()
