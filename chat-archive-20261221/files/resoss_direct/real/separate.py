"""Post-hoc stability diagnostic. No state information at test time."""
from direct import *
def run():
    d=load();S=d['S'];q=d['q'];t=d['trial'];base=S[:,2,2];state=d['state']
    info=json.loads((ROOT/'models.json').read_text(encoding='utf8'))
    saved={};sums=[];cals=[];windows=[]
    for training in ('pooled','separate'):
        mat=np.zeros((len(t),5))
        def get(key):
            if training=='pooled':return info['models'][key]
            if key not in saved:
                mask=np.isin(t,list(map(int,key.split('-'))))
                fit=identify(S[mask],q[mask],t[mask],state[mask])
                saved[key]={'direct':fit['direct'],'legacy':fit['legacy']}
            return saved[key]
        for plan in info['plans']:
            if plan['scheme']!='outer':continue
            ix=t==plan['test'][0];cal=~ix
            w=infer(get(plan['train']),q[ix],'direct')
            wi=np.empty((cal.sum(),8))
            for j,key in plan['inner'].items():
                sub=t[cal]==int(j)
                wi[sub]=infer(get(key),q[cal][sub],'direct')
            g=limit(S[cal],wi)
            z={}
            for s in ['Baseline','Damaged']:
                sub=state[cal]==s
                z[s]=limit(S[cal][sub],wi[sub])
                z[s+'_active']=int((coefficients(S[cal][sub],wi[sub])[0]>0).sum())
            h=min(z['Baseline'],z['Damaged'])
            cals.append(dict(training=training,fold=int(plan['test'][0]),**z,pooled=g,separate=h))
            a,b=coefficients(S[ix],w)
            mat[ix]=np.column_stack([a,b,np.ones_like(a),np.full_like(a,g),np.full_like(a,h)])
        for j,policy in enumerate(('raw','pooled','separate')):
            a,b,g=mat[:,[0,1,j+2]].T
            groups={'all':np.ones(len(t),bool),'Baseline':state=='Baseline','Damaged':state=='Damaged'}
            groups.update({f't{i}':t==i for i in TRIALS})
            for key,idx in groups.items():
                item=dict(training=training,policy=policy,group=key,**summary(a[idx],b[idx],g[idx],base[idx]))
                sums.append(item)
                if key in ('all','Damaged'):print(training,policy,key,*[round(float(item[k]),5) for k in
                                  ['active','improved','errors','effective','wrong','tail','gain']])
            for i in range(len(t)):
                windows.append(dict(training=training,policy=policy,trial=t[i],offset=d['end'][i],
                                A=a[i],B=b[i],gamma=g[i],delta=g[i]*(g[i]*a[i]+b[i])))
    write('state_calibration',cals);write('state_summary',sums);write('state_windows',windows)
    (ROOT/'state_models.json').write_text(json.dumps(saved,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
