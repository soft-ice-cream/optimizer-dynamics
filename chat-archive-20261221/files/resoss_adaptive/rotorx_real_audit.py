"""Check multi-sensor group aggregates against per-acquisition numeric archives."""
from rotorx_core import *
from rotorx_light_audit import require, TAGS
POOLED={'wide':('d10','d30'),'even':('d05','d15','d25')}
FIELDS=('delta','distance','harm','gain','hurt','help')
def audit_case(tag,m,method,extra):
    stem=method+'_'+tag
    d=load(SAVE/f'{stem}_{m}.npz')
    records=d['records'];ids=d['ids']
    names,j,n=np.unique(ids,return_inverse=True,return_counts=True)
    j=j.ravel();k=len(names)
    hours=HORIZONS[:3]if tag=='tail'else HORIZONS
    require(k==(12 if tag in ('even','d05','d15','d25')else 24)and np.all(n==50),stem,m)
    require(len(set(records))==len(records)==len(ids)and np.array_equal(records,np.sort(records)),stem,m)
    require(tuple(d['grid'])==hours and int(d['order'])==m,stem,m)
    ref=load(SAVE/f'path_{tag}_{m}.npz')
    for a in ('records','ids','grid','condition','frequency','order'):
        require(np.array_equal(ref[a],d[a]),stem,m,a)
    if method=='multi':
        for a in ('base','brown','white','local_half','source_half'):
            require(np.array_equal(d['risk_single_'+a],ref['risk_'+a]),stem,m,a)
    if tag in POOLED:
        others=[load(SAVE/f'{method}_{src}_{m}.npz')for src in POOLED[tag]]
        for key,v in d.items():
            if key in ('records','ids','grid','condition','frequency','order'):
                require(all(np.array_equal(v,u[key])for u in others),stem,m,key)
                continue
            mean=np.mean([x[key]for x in others],axis=0,dtype=float)
            require(np.max(abs(v-mean))<1.e-10,stem,m,key)
    if tag not in POOLED and method=='drop':
        power=d['power'];scale=d['normalizer']
        require(power.shape==scale.shape==(len(ids),4,len(hours)) and np.min(scale)>0,stem,m,'energy')
        for h in names:
            sel=ids==h
            energy=power[sel].mean(0)
            q=scale[sel]*energy
            require(np.max(abs(q-q[:,:,[0]]))<1.e-8*(1.+np.max(abs(q))),stem,m,'normalizer depends on future')
    def group(x):
        require(x.shape[1:]==(len(ids),len(hours))and np.isfinite(x).all(),stem,m,x.shape)
        return np.bincount(j,weights=x.mean((0,2),dtype=float))/n
    db={(r['key'],r['group']):r for r in read(stem+'_groups')if int(r['m'])==m}
    expected={'mean':'risk'}
    if method in ('drop','fusion'):expected.update(nmse='value',normalized='normalized')
    if method=='fusion':
        z=load(SAVE/f'drop_{tag}_{m}.npz')
        for key in ('gate_basic','gate_clock','gate_full','gate_direct','ridge_basic','ridge_full','select_all','clock2'):
            for metric in ('risk','value','normalized'):
                require(np.array_equal(d[metric+'_old_'+key],z[metric+'_'+key]),stem,m,'old',key)
    methods=[key[5:]for key in d if key.startswith('risk_')]
    require(len(db)==len(methods)*k,stem,m,'group table')
    maxerr=0.
    for key in methods:
        for label,f in expected.items():
            x=d[f+'_'+key]
            require(x.shape[0]in (1,3,5) and np.min(x)>=0.,stem,m,key)
            report=np.array([float(db[key,str(h)][label])for h in names])
            maxerr=max(maxerr,float(np.max(abs(group(x)-report)/(1.+abs(report)))))
    if method=='drop':
        for key in ('cross','within','ou','first','harmonic'):
            for t,label in enumerate(('phase','normalized')):
                values={f:group(d['identity_'+key+'_'+f][...,t][None])for f in FIELDS}
                p,q,r,s,b,c=(values[a]for a in FIELDS)
                require(np.max(abs(p+r-s))<1.e-8 and np.min(q)>=0.,stem,key)
                require(np.max(c+b)<=1.+1.e-10,stem,key)
                for i,g in enumerate(names):
                    extra.append(dict(tag=tag,m=m,key=key,metric=label,group=g,**{k:x[i]for k,x in values.items()}))
    require(maxerr<2.e-11,stem,m,maxerr)
    return dict(method=method,tag=tag,m=m,records=len(ids),units=k,means=len(methods),max_error=maxerr)
def run(method):
    extra=[];rows=[]
    for t in TAGS[:-1]:
        for m in (2,3,4):
            rows.append(audit_case(t,m,method,extra))
        print(method,t,sum(r['means']for r in rows),max(r['max_error']for r in rows),flush=True)
    write(method+'_audit',rows)
    if method=='drop':
        require(len(extra)==30*sum(12 if t in ('even','d05','d15','d25')else 24 for t in TAGS[:-1]),len(extra))
        write('drop_identity_groups',extra)
if __name__=='__main__':
    for method in sys.argv[1:]or ('multi','drop','fusion'):run(method)
