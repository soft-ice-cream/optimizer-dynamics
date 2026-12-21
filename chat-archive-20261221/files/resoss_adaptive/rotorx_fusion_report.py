"""Velocity, angular perturbation and learning comparisons fixed before scoring."""
from rotorx_rate_report import *
MAP=('ridge_static','ridge_band','ridge_reverse','ridge_clocklow','ridge_clockhigh','ridge_jitter',
     'ridge_slope','ridge_anchored','ridge_velocity','ridge_radial','ridge_tangent','plain_static',
     'plain_clock','diagonal_static','diagonal_clock','ridge_integral','finite_clock','old_gate_basic',
     'old_ridge_basic','old_select_all','old_clock2','choose_static','choose_all','choose_clock',
     'choose_jitter','gate_clock','linear_clock')
JOINT=('ridge_integral','finite_band','finite_reverse','finite_independent','finite_jitter','finite_slope',
     'ridge_static','ridge_clock','ridge_velocity','ridge_jitter','plain_integral','diagonal_integral',
     'plain_clock','diagonal_clock','old_gate_basic','old_ridge_basic','old_clock2',
     'choose_all','choose_clock','choose_jitter','gate_clock','linear_clock')
DOT=('ridge_integral','ridge_dot_band','ridge_dot_first','ridge_dot_reverse','ridge_dot_independent',
     'ridge_dot_jitter','ridge_dot_slope','ridge_dot_scale','ridge_dot_confidence','plain_dot_clock',
     'diagonal_dot_clock','ridge_static','ridge_clock','finite_clock','old_gate_basic','gate_clock')
LEARN=('gate_none','gate_static','gate_band','gate_reverse','gate_independent','gate_jitter','gate_slope',
      'linear_none','linear_static','linear_clock','linear_band','linear_reverse','linear_independent',
      'linear_jitter','linear_slope','old_gate_basic','old_gate_clock','old_gate_full','old_gate_direct',
      'old_ridge_basic','old_ridge_full','choose_all','choose_clock','choose_static','ridge_static',
      'ridge_clock','finite_clock','ridge_integral')
TESTS={'ridge_clock':MAP,'finite_clock':JOINT,'ridge_dot_clock':DOT,'gate_clock':LEARN}
def report(tag):
    cases=[];summary=[];contrasts={k:[]for k in TESTS}
    for m in (2,3,4):
        d=load(SAVE/f'fusion_{tag}_{m}.npz');ids=d['ids'];g=np.unique(ids)
        assert np.array_equal(d['grid'],GAPS[tag])and int(d['order'])==m
        assert len(g)==(12 if tag in SUBSET else 24)
        assert len(d['records'])==len(set(d['records']))==50*len(g)
        names=[k[5:]for k in d if k.startswith('risk_')]
        stats={}
        for name in names:
            z={k:unit_means(ids,d[k+'_'+name])[1]for k in ('risk','value','normalized')}
            if not all(np.isfinite(w).all()for w in z.values()):raise ArithmeticError(name)
            val={k:w.mean((0,2))for k,w in z.items()}
            q=z['risk']
            stats[name]=val
            summary.append(dict(m=m,key=name,units=len(g),mean=val['risk'].mean(),
                 nmse=val['value'].mean(),normalized=val['normalized'].mean(),
                 seed_sd=q.mean((1,2)).std(ddof=1)if len(q)>1 else '',
                 **{f'h{h}':v for h,v in zip(GAPS[tag],q.mean((0,1)))}))
            for j,k in enumerate(g):cases.append(dict(m=m,key=name,group=k,
                   mean=val['risk'][j],nmse=val['value'][j],normalized=val['normalized'][j]))
        for main,controls in TESTS.items():
            a=stats[main]
            for other in controls:
                b=stats[other]
                diff=b['risk']-a['risk']
                lo,hi=confidence(diff)
                contrasts[main].append(dict(m=m,key=main,other=other,mean=a['risk'].mean(),alt=b['risk'].mean(),
                   delta=diff.mean(),percent=100.*diff.mean()/b['risk'].mean(),low=lo,high=hi,
                   wins=(diff>0).sum(),groups=len(g),p=exact(diff),holm='',**boot(g,diff),
                   nmse=(b['value']-a['value']).mean(),normalized=(b['normalized']-a['normalized']).mean()))
    write('fusion_'+tag+'_means',summary)
    write('fusion_'+tag+'_groups',cases)
    for main,v in contrasts.items():
        holm(v);write(f'fusion_{tag}_{main}_comparisons',v)
        print(tag,main,len(v),'wins',sum(r['delta']>0. and r['holm']<.05 for r in v),
              'losses',sum(r['delta']<0. and r['holm']<.05 for r in v),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or tuple(GAPS)[:-1]:report(tag)
