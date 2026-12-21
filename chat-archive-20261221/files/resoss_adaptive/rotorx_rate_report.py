"""Means, crossed contrasts and diagnostic moment shifts from score archives."""
from rotorx_report import *
CONTROL_RATE=('base','constant','square','cube','split','reverse','first','target',
        'white','white_inv','white_rate','speed_split','acceleration','scale',
        'confidence','temperature','precision')
GAPS={t:HORIZONS for t in ('wide','even','d05','d10','d15','d20','d25','d30','rotor')}
GAPS.update(tail=HORIZONS[:3],far=(8,8))
SUBSET=('even','d05','d15','d25')
def rate_reports(tag,prefix='rate',main='rate',control=CONTROL_RATE):
    pairs=[];means=[];tasks=[];cross=[];probes=[]
    for m in (2,3,4):
        d=load(SAVE/f'{prefix}_{tag}_{m}.npz')
        assert np.array_equal(d['grid'],GAPS[tag])and int(d['order'])==m
        u=np.unique(d['ids'])
        assert len(u)==(12 if tag in SUBSET else 24)
        assert len(d['records'])==len(np.unique(d['records']))==len(u)*50
        z={}
        for key,value in d.items():
            if not key.startswith('risk_'):continue
            name=key[5:]
            units,values=unit_means(d['ids'],value)
            assert np.array_equal(units,u) and np.isfinite(values).all()
            q=values.mean((0,2));z[name]=q
            means.append(dict(m=m,key=name,mean=q.mean(),
                **{f'query{i}':r for i,r in enumerate(values.mean((0,1)))}))
            for k,v in zip(u,q):tasks.append(dict(m=m,key=name,group=k,mean=v))
        for other in control:
            a=z[main];b=z[other];delta=b-a
            lo,hi=confidence(delta)
            pairs.append(dict(m=m,key=main,other=other,mean=a.mean(),alt=b.mean(),delta=delta.mean(),
                        percent=100.*delta.mean()/b.mean(),lo=lo,hi=hi,wins=(delta>0).sum(),groups=len(delta),
                        p=exact(delta),holm='',**boot(u,delta)))
            c,v,g=crossed(u,delta)
            for axis0,n,x in [('condition',c,g.mean(1)),('frequency',v,g.mean(0))]:
                for label,val in zip(n,x):cross.append(dict(m=m,key=main,other=other,axis=axis0,level=label,delta=val))
        probe=lambda x:unit_means(d['ids'],x[None])[1].mean((0,2))
        for key,value in d.items():
            if not key.startswith('moment_'):continue
            method=key[7:];a=probe(value);b=probe(d['square_'+method])
            coef=a.mean()/b.mean()
            lo,hi=confidence(a)
            probes.append(dict(m=m,key=method,moment=a.mean(),norm=b.mean(),coefficient=coef,
                        risk_slope=-2.*a.mean(),lo=lo,hi=hi,positive=(a>0).sum(),p=exact(a),holm=''))
    holm(pairs);holm(probes)
    assert len(pairs)==3*len(control)
    for k,v in [('means',means),('comparisons',pairs),('groups',tasks),('axes',cross),('probes',probes)]:
        if v:write(f'{prefix}_{tag}_{k}',v)
    print(tag,'win',sum(r['delta']>0 and r['holm']<.05 for r in pairs),
              'loss',sum(r['delta']<0 and r['holm']<.05 for r in pairs))
if __name__=='__main__':
    for key in sys.argv[1:]or GAPS:rate_reports(key)
