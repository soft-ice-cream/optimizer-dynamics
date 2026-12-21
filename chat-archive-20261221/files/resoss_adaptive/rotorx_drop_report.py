"""Instrument-condition-paired contrasts and ideal-versus-real gain diagnostics."""
from rotorx_rate_report import *
MAIN=('band1','trend','diag','spatial0','spatial2','reg2','radial1','complex1','reverse1','linear1','ou4','ou_band',
      'projection_first','projection_harmonic','ar','dmd','wide','cross','select_simple','select_band',
      'select_clock','select_ou','select_all','ridge_basic','ridge_full','gate_full','gate_clock',
      'gate_basic','gate_direct','gate_band','gate_ou')
SECOND=('trend','diag','spatial0','spatial2','reg2','radial1','complex1','linear1','ou4','ar','dmd',
       'wide','cross','select_simple','select_ou','ridge_basic','gate_basic')
NEURAL=('gate_basic','gate_full','gate_band','gate_direct','gate_radial','gate_complex','gate_ou',
        'ridge_basic','ridge_full','clock1','band1','trend','select_all')
TESTS={'clock1':MAIN,'band1':SECOND,'gate_clock':NEURAL}
SCENES=('wide','even','d10','d30','d05','d15','d25','rotor','tail','d20')
def report(tag):
    cases=[];summary=[];contrasts={k:[]for k in TESTS};diagnosis=[]
    for m in (2,3,4):
        d=load(SAVE/f'drop_{tag}_{m}.npz');ids=d['ids'];g=np.unique(ids)
        assert np.array_equal(d['grid'],GAPS[tag])and int(d['order'])==m
        assert len(g)==(12 if tag in SUBSET else 24)
        assert len(d['records'])==len(set(d['records']))==50*len(g)
        def group_matrix(w):return unit_means(ids,w)[1].mean((0,2))
        names=[k[5:]for k in d if k.startswith('risk_')]
        stats={}
        for name in names:
            val={k:group_matrix(d[k+'_'+name])for k in ('risk','value','normalized')}
            q=unit_means(ids,d['risk_'+name])[1]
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
        for label in ('cross','within','ou','first','harmonic'):
            for metric,idx in [('phase',0),('normalized',1)]:
                diag={k:group_matrix(d[f'identity_{label}_{k}'][...,idx][None])for k in ('delta','distance','harm','gain','hurt','help')}
                diff=diag['delta']-diag['distance']
                assert np.max(abs(diag['gain']-diag['harm']-diag['delta']))<1.e-8
                lo,hi=confidence(diff)
                diagnosis.append(dict(m=m,key=label,metric=metric,**{k:v.mean()for k,v in diag.items()},
                     residual=diff.mean(),low=lo,high=hi,wins=(diff>0).sum(),groups=len(g),p=exact(diff),holm=''))
    holm(diagnosis)
    write('drop_'+tag+'_identity',diagnosis)
    write('drop_'+tag+'_means',summary)
    write('drop_'+tag+'_groups',cases)
    for main,v in contrasts.items():
        holm(v);write(f'drop_{tag}_{main}_comparisons',v)
        print(tag,main,len(v),'wins',sum(r['delta']>0. and r['holm']<.05 for r in v),
              'losses',sum(r['delta']<0. and r['holm']<.05 for r in v),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or SCENES:report(tag)
