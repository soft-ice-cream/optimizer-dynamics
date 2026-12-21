"""Breach of the observable orthogonality condition, grouped by acquisition."""
from rotorx_real_projection import *
from rotorx_report import confidence,exact,holm,boot
def probes():
    d=data('rotor2',True)
    optical=load(LAMP)['samples'].astype(complex).repeat(4,axis=0)
    r=read('teacher_params_0_2')+read('teacher_params_1_2')
    rate={int(row['fold']):float(row['rate'])for row in r if int(row['n'])==40}
    assert len(rate)==24
    model=load(file('rotor2'))['spec'][:,:,1].astype(complex)
    groups=[];rows=[]
    for f,g in enumerate(np.unique(d['ids'])):
        a,_,select=partitions(d,f)
        assert np.array_equal(select,d['ids']==g)
        p,_=slope(d['hist'][a,:,0],optical[a,:H],d['frequency'][a],.2)
        est=np.median([np.median(p[d['ids'][a]==group])for group in np.unique(d['ids'][a])])
        assert abs(est-rate[f])<1.e-12
        q=cut(d,select)
        teachers,_=labels(q,optical[select],est)
        teachers['realGLS']=label(q,optical[select],est)[0]
        truth=teachers.pop('hard')
        x,y=unit(q['hist']).transpose(2,0,1)
        base=dict(spectral=model[select],transfer=(y*x.conj()**2).mean(1)[:,None]*unit(q['ref'])**2,
                    hold=np.broadcast_to(y[:,[-1]],truth.shape))
        for method,corrected in teachers.items():
            for name,test in base.items():
                # This difference in population loss can be measured without
                # knowing the true conditional expectation of the target.
                raw=(test.conj()*truth).real
                adj=(test.conj()*corrected).real
                for j,h in enumerate(HORIZONS):
                    groups.append(dict(teacher=method,probe=name,group=g,h=h,delta=float((adj-raw)[:,j].mean()),
                         raw=float(raw[:,j].mean()),adjusted=float(adj[:,j].mean()),pred2=float(np.mean(abs(test[:,j])**2))))
    ids=np.unique(d['ids'])
    for method in VARIANTS[1:]+('realGLS',):
        for name in ('spectral','transfer','hold'):
            for h in HORIZONS:
                a=[v for v in groups if v['teacher']==method and v['probe']==name and v['h']==h]
                assert np.array_equal(ids,[v['group']for v in a])
                delta=np.array([v['delta']for v in a])
                mean=lambda k:np.mean([v[k]for v in a])
                lo,hi=confidence(delta)
                rows.append(dict(teacher=method,probe=name,h=h,delta=delta.mean(),lo=lo,hi=hi,
                    change_loss=-2.*delta.mean(),raw=mean('raw'),adjusted=mean('adjusted'),
                    raw_best_scale=mean('raw')/mean('pred2'),teacher_best_scale=mean('adjusted')/mean('pred2'),
                    negative=(delta<0.).sum(),p=exact(delta),holm='',**boot(ids,delta)))
    holm(rows);assert len(rows)==84
    write('probe_groups',groups);write('probes',rows)
    print('total',len(rows),'reject',sum(r['holm']<.05 for r in rows))
    for k in VARIANTS[1:]+('realGLS',):
        b=[r for r in rows if r['teacher']==k]
        print(k,sum(r['holm']<.05 for r in b),[(round(r['delta'],5),round(r['holm'],5))for r in b if r['probe']=='spectral'])
if __name__=='__main__':probes()
