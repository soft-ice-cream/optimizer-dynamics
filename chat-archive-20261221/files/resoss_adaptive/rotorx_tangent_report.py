"""Read-only score input. Rebuild all conditional-tangent result tables."""
from rotorx_report import *
COMPS=('base','plain','split','reverse','jitter','bend','drift','unscaled','raw_shared','local_half','source_half')
TAGS=('rotor','tail','short','far')
def tables(tag):
    pairs=[];means=[];record=[];probes=[];axes=[]
    grids={'rotor':HORIZONS,'tail':HORIZONS[:3],'short':HORIZONS,'far':(8,8)}
    for m in (2,3,4):
        z=load(SAVE/f'tangent_{tag}_{m}.npz')
        assert np.array_equal(z['grid'],grids[tag]) and int(z['order'])==m
        ids=z['ids'];u=np.unique(ids)
        assert len(u)==(12 if tag=='short'else 24)
        assert len(z['records'])==len(np.unique(z['records']))==len(u)*50
        stats={}
        for key,val in z.items():
            if not key.startswith('risk_'):continue
            method=key[5:]
            g,v=unit_means(ids,val)
            assert np.array_equal(u,g)and np.isfinite(v).all()
            per_group=v.mean((0,2))
            stats[method]=per_group
            means.append(dict(m=m,key=method,mean=per_group.mean(),
                  **{f'query{j}':v0 for j,v0 in enumerate(v.mean((0,1)))}))
            for label,p in zip(g,per_group):
                record.append(dict(m=m,key=method,group=label,mean=p))
        for name in COMPS:
            a=stats['shared'];b=stats[name];delta=b-a
            lo,hi=confidence(delta)
            pairs.append(dict(m=m,key='shared',other=name,mean=a.mean(),alt=b.mean(),delta=delta.mean(),
                    percent=100.*delta.mean()/b.mean(),lo=lo,hi=hi,wins=(delta>0).sum(),groups=len(delta),
                    p=exact(delta),holm='',**boot(u,delta)))
            c,v,mat=crossed(u,delta)
            for axis0,label,x in [('condition',c,mat.mean(1)),('speed',v,mat.mean(0))]:
                for lev,s in zip(label,x):axes.append(dict(m=m,other=name,axis=axis0,level=lev,delta=s))
        for k,arr in z.items():
            if not k.startswith('slope_'):continue
            method=k[6:]
            probe=lambda mat:unit_means(ids,mat[None])[1].mean((0,2))
            s=probe(arr)
            norm=probe(z['length_'+method]).mean()
            e=probe(z['evidence_'+method])
            lo,hi=confidence(s)
            probes.append(dict(m=m,key=method,inner=s.mean(),norm=norm,coefficient=s.mean()/norm,
                          risk_slope=-2.*s.mean(),lo=lo,hi=hi,positive=(s>0).sum(),evidence=e.mean(),
                          favored=(e>0).sum(),p=exact(s),holm=''))
    holm(pairs);holm(probes)
    assert len(pairs)==33 and len(probes)==21
    for key,values in [('means',means),('comparisons',pairs),('groups',record),('axes',axes),('probes',probes)]:
        write(f'tangent_{tag}_{key}',values)
    print(tag,'n',len(pairs),'positive',sum(r['delta']>0 and r['holm']<.05 for r in pairs),
              'negative',sum(r['delta']<0 and r['holm']<.05 for r in pairs))
if __name__=='__main__':
    for tag in sys.argv[1:]or TAGS:tables(tag)
