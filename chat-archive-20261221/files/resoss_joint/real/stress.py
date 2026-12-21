"""Post hoc diagnostic of pooling vs. separate state or trial requirements."""
from joint import *

def run():
    fitted=json.loads((ROOT/'fits.json').read_text(encoding='utf8'))
    models=fitted['models']
    d=data()
    t=d['trial'];q=d['q'];S=d['S'];base=S[:,2,2]
    rows=[];table=[]
    for method in ['legacy','joint']:
        for label in ['all','state','trial']:
            loss=np.full(len(t),np.nan)
            for split in fitted['splits']:
                if split['scheme']!='outer':continue
                trial=split['test'][0]
                mask=t!=trial
                groups=np.ones(len(t)) if label=='all' else (d['state'] if label=='state' else t)
                w=np.zeros((len(t),D))
                for key,model in split['inner'].items():
                    tr=t==int(key)
                    w[tr]=choose(models[model],q[tr],method)
                val=[]
                # Calibration uses only groups present in the inner validation folds.
                for tag in np.unique(groups[mask]):
                    cal=mask&(groups==tag)
                    g=calibrate(S[cal],w[cal])
                    val.append((g['both'],str(tag),g['frequency'],g['tail']))
                coeff,tag,fq,tl=min(val)
                test=t==trial
                full=choose(models[split['fit']],q[test],method)
                v=F64+coeff*(full-F64)
                loss[test]=np.einsum('ni,nij,nj->n',v,S[test],v)
                rows.append(dict(method=method,policy=label,test=trial,scale=coeff,limiting=tag,
                                 frequency_at_limit=fq,tail_at_limit=tl))
            assert np.isfinite(loss).all()
            targets={'all':np.ones(len(t),bool)}
            targets.update({s:d['state']==s for s in ['Baseline','Damaged']})
            targets.update({f't{i}':t==i for i in TRIALS})
            for tag,mask in targets.items():
                result=dict(method=method,policy=label,group=tag,
                            **summarize(loss[mask],base[mask],t[mask]))
                table.append(result)
                if tag in ('all','Damaged'):
                    print(method,label,tag,*[round(float(result[k]),5) for k in ('loss','gain','count02','count10','top1','max_extra')])
    write('stress_scales',rows)
    write('stress_summary',table)
if __name__=='__main__':run()
