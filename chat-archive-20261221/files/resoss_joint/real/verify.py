"""Independent offline reconstruction from the archived real-data error Gram matrices."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def records(name):
    with (R/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def close(first,second,atol=2.e-8):
    np.testing.assert_allclose(np.asarray(first,float),np.asarray(second,float),atol=atol,rtol=2.e-8)
def ids(s):return set(map(int,s.split('-')))

def verify():
    digest=hashlib.sha256((R/'statistics.npz').read_bytes()).hexdigest()
    assert digest=='b9a94d8c2f7756a33357ae6cdfc2b6960fe4d3d0d1622caed0c5ff83c0a49b57'
    with np.load(R/'statistics.npz') as f:
        t,q,S,offset=f['trial'],abs(f['corr']),f['S'],f['end']
        assert f['maxdiff']<1e-8
    assert S.shape==(306,8,8) and np.linalg.eigvalsh(S).min()>-1.e-7
    trials=set(range(1,18))
    for i in trials:close(offset[t==i],10096+4352*np.arange(18))
    meta=json.loads((R/'ranges.json').read_text(encoding='utf8'))
    states=np.array([meta[str(i)]['info']['state'] for i in t])
    assert np.array_equal(states=='Damaged',t>=15)
    fitted=json.loads((R/'fits.json').read_text(encoding='utf8'))
    models=fitted['models']
    assert len(models)==154
    eye=np.eye(8)
    base=eye[2]
    b=S[:,2,2]
    for k,rec in models.items():
        tr=np.isin(t,list(ids(k)))
        group=q>=.95
        close([rec['lo'],rec['hi']],[q[tr&~group].max(),q[tr&group].min()])
        for c in [0,1]:
            use=tr&(group==c)
            G=S[use]
            M=G.mean(0)+1.e-6*eye
            a,w=[np.array(rec[m][c]) for m in ('legacy','joint')]
            close([a.sum(),w.sum()],[1.,1.])
            assert min(a.min(),w.min())>=-1.e-10
            assert np.min(M@a-a@M@a)>-1.e-8
            assert a@M@a<=w@M@w+1.e-8<=base@M@base+2.e-8
            extra=np.array([w@u@w-u[2,2] for u in G])
            assert np.mean(np.logaddexp(0,extra/.00002)*.00002)<.001000001
            assert np.max(extra)<.10000001
    splits=fitted['splits']
    assert len(splits)==18
    assert sorted([x['test'][0] for x in splits[1:]])==sorted(trials)
    for s in splits:
        test=set(s['test'])
        tr=ids(s['fit'])
        cal=set(map(int,s['inner']))
        assert not (test&(tr|cal))
        if s['scheme']=='old':
            assert tr=={1,9,10,11,13} and cal=={2,5,8,12,14} and test=={3,4,6,7,15,16,17}
        else:assert tr==cal==trials-test
        for i,key in s['inner'].items():
            assert ids(key)==tr-{int(i)}
            assert not (test&ids(key))
    fixed={'fir64':base,'fir256':eye[4],'fir512':eye[6],'uniform':np.ones(8)/8}
    def predictor(key,name,idx):
        if name in fixed:return np.tile(fixed[name],(len(idx),1))
        model=models[key]
        v=np.array([model[name.split('_')[0]][int(q[i]>=.95)] for i in idx])
        if name.endswith('_guard'):
            v[(q[idx]>model['lo'])&(q[idx]<model['hi'])]=base
        return v
    def risk(indices,w,factor):
        u=base+factor*(w-base)
        return (np.expand_dims(u,1)@S[indices]@np.expand_dims(u,2)).ravel()-b[indices]
    def check_limits(i,w,g,kind):
        def ok(z):
            x=np.sort(risk(i,w,z))[::-1]
            if kind=='frequency':return np.mean(x>.02+1.e-10)<=.05
            return np.mean(x[:int(np.ceil(len(i)*.01))])<=.10+1.e-10
        assert 0<=g<=1 and ok(g)
        if g<1.-1.e-6:assert not ok(g+1.e-6)
    cal={(v['scheme'],int(v['test']),v['method'],v['policy']):v for v in records('calibration')}
    stress={(v['method'],int(v['test']),v['policy']):v for v in records('stress_scales')}
    window=records('windows')
    outputs={}
    for s in splits:
        label=s['scheme']
        test=0 if label=='old' else s['test'][0]
        ii=np.flatnonzero(np.isin(t,s['test']))
        ix=np.flatnonzero(np.isin(t,list(map(int,s['inner']))))
        for name in list(fixed)+['legacy','joint','joint_guard','legacy_guard']:
            w=predictor(s['fit'],name,ii)
            g={'full':1.}
            if name not in fixed:
                old=np.empty((len(ix),8))
                for i,key in s['inner'].items():
                    mask=t[ix]==int(i)
                    old[mask]=predictor(key,name,ix[mask])
                for mode in ('full','frequency','tail','both'):
                    v=cal[label,test,name,mode]
                    g[mode]=float(v['scale'])
                    z=risk(ix,old,g[mode])
                    close([v['rate02'],v['top1']],[np.mean(z>.02+1.e-10),np.sort(z)[::-1][:int(np.ceil(.01*len(z)))].mean()])
                    if mode in ('frequency','tail'):check_limits(ix,old,g[mode],mode)
                close(g['both'],min(g['frequency'],g['tail']))
                if label=='outer' and name in ('legacy','joint'):
                    for policy,tag in [('all',np.ones(len(ix))),('trial',t[ix]),('state',states[ix])]:
                        row=stress[name,test,policy]
                        scale=float(row['scale'])
                        groups=np.unique(tag)
                        assert str(row['limiting']) in map(str,groups)
                        for group_id in groups:
                            use=tag==group_id
                            z=risk(ix[use],old[use],scale)
                            assert np.mean(z>.02+1.e-10)<=.05
                            assert np.sort(z)[::-1][:int(np.ceil(.01*len(z)))].mean()<=.100000001
                            if str(group_id)==row['limiting']:
                                fq=float(row['frequency_at_limit'])
                                tail=float(row['tail_at_limit'])
                                close(scale,min(fq,tail))
                                check_limits(ix[use],old[use],fq,'frequency')
                                check_limits(ix[use],old[use],tail,'tail')
                        outputs.setdefault(('extra',name,policy),np.full(len(t),np.nan))[ii]=risk(ii,w,scale)
            for pol,v in g.items():
                outputs.setdefault((label,name,pol),np.full(len(t),np.nan))[ii]=risk(ii,w,v)
    assert len(window)==(126+306)*20
    for key,vector in outputs.items():
        if key[0]=='extra':continue
        rows=[v for v in window if (v['scheme'],v['method'],v['policy'])==key]
        ix=np.isfinite(vector)
        for name,value in [('trial',t),('offset',offset),('base',b),('excess',vector),('loss',vector+b)]:
            close([v[name] for v in rows],value[ix])
    for row in records('summary')+records('stress_summary'):
        z=outputs[row.get('scheme','extra'),row['method'],row['policy']]
        grp=row['group']
        mask=np.isfinite(z)
        if grp.startswith('t'):mask&=t==int(grp[1:])
        elif grp!='all':mask&=states==grp
        d=z[mask];x=b[mask]
        assert np.isfinite(d).all() and len(x)==int(row['n'])
        loss=x+d
        frac=.01*len(d);top=np.sort(d)[::-1]
        vals=[d[t[mask]==i] for i in np.unique(t[mask])]
        for k,v in dict(base=x.mean(),loss=loss.mean(),gain=-100*d.mean()/x.mean(),
           count02=sum(d>.02+1.e-10),count10=sum(d>.10+1.e-10),rate02=np.mean(d>.02+1.e-10),
           rate10=np.mean(d>.10+1.e-10),top1=top[:int(np.ceil(frac))].mean(),
           cvar99=top@np.clip(frac-np.arange(len(d)),0,1)/frac,
           max_extra=max(d),positive=np.maximum(0,d).mean(),worse=np.mean(d>1.e-10),
           worst_trial_average=max(np.mean(z) for z in vals),
           worst_trial_rate=max(np.mean(z>.02+1.e-10) for z in vals)).items():
            close(row[k],v)
    print('PASS 306 windows, 154 fits, 17 outer folds, inner exclusions, constraints, calibration and severity tables.')
if __name__=='__main__':verify()
