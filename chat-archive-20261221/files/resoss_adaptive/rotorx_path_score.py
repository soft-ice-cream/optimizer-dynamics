"""Single-use outcome evaluation with paired numerical repeats and frozen controls."""
from rotorx_path_run import SETTINGS,SCENES,active_rows,additional,file
from rotorx_rate_score import POOLED,blank,store,sample,GRIDS
from rotorx_core import *
def risk_file(tag,m):return SAVE/f'path_{tag}_{m}.npz'
def estimates(tag,m):
    d,fold=active_rows(tag,m)
    sel=additional(d)
    est={};rows=[];rep={}
    for kind in SETTINGS:
        a=[];b=[]
        for j,h in enumerate(GRIDS[tag]):
            rec=load(file(kind,tag,m,j))
            assert np.array_equal(rec['sensor'],d['sensor'])and np.array_equal(rec['note'],d['note'])
            assert np.array_equal(rec['fold'],fold)and np.array_equal(rec['extra'],sel)
            a.append(rec['mean']);b.append(rec['second'])
            assert np.isfinite(a[-1]).all()and np.isfinite(b[-1]).all()
            rows.append(dict(tag=tag,m=m,method=kind,j=j,h=h,seconds=float(rec['elapsed']),
                  n=len(a[-1]),active=np.sum(rec['count']>0),poor=np.sum(rec['diversity']<.1),
                  min_ess=rec['diversity'].min(),avg_ess=rec['diversity'].mean(),
                  secondary_ess=rec['quality'].mean(),second_low=np.sum(rec['quality']<.1),
                  peak=rec['peak'].max(),gradient=rec['gradient'].max(),unfinished=np.sum(rec['gradient']>1.e-3),
                  indefinite=np.sum(rec['smallest']<=0.),omitted=rec['bound'].max()))
        est[kind]=np.stack(a,axis=1)
        rep[kind]=np.stack(b,axis=1)
    return d,est,rep,rows
def score_one(tag,m):
    d,pred,repeats,costs=estimates(tag,m)
    sel=additional(d)
    y=sample(tag,m,True)['target']
    out=blank(d,'path');out['grid']=np.asarray(GRIDS[tag])
    cases=[];repeat_rows=[]
    for name,p in pred.items():
        store(out,d,name,abs(p[None]-y)**2)
        high=repeats[name]
        error=abs(p[sel]-high)
        primary=abs(p[sel]-y[sel])**2
        secondary=abs(high-y[sel])**2
        change=secondary-primary
        for ix,idx in enumerate(np.flatnonzero(sel)):
            cases.append(dict(tag=tag,m=m,method=name,group=d['ids'][idx],note=d['note'][idx],
                 sensor=d['sensor'][idx],primary=primary[ix].mean(),second=secondary[ix].mean(),
                 gap=change[ix].mean(),error2=np.mean(error[ix]**2),high=error[ix].max()))
        repeat_rows.append(dict(tag=tag,m=m,method=name,records=int(sel.sum()),n=error.size,
               rms=np.sqrt(np.mean(error**2)),max_error=error.max(),median=np.median(error),
               delta=change.mean(),mean_absolute=np.mean(abs(change)),risk=primary.mean(),repeat=secondary.mean()))
    prior=load(SAVE/f'prior_{tag}_{m}.npz')
    neural=load(SAVE/f'network_{tag}_{m}.npz')
    for k in ('records','grid','order','ids','condition','frequency'):
        assert np.array_equal(out[k],prior[k])and np.array_equal(out[k],neural[k])
    for key,src in [('base','base'),('linear','rate'),('white_linear','white_rate'),('constant','constant'),
                    ('bridge','bridge'),('uniform','uniform'),('uniform_rate','uniform_rate'),
                    ('uniform_white_rate','uniform_white_rate')]:
        out['risk_'+key]=prior['risk_'+src]
    for k in ('risk_local_half','risk_source_half'):out[k]=neural[k]
    assert sum(k.startswith('risk_')for k in out)==13
    archive(risk_file(tag,m),out,True)
    return costs,cases,repeat_rows
def merge(tag,m):
    d=[load(risk_file(k,m))for k in POOLED[tag]]
    out={}
    for k,v in d[0].items():
        if k.startswith('risk_'):out[k]=np.mean([item[k]for item in d],axis=0,dtype=float)
        else:
            assert all(np.array_equal(item[k],v)for item in d)
            out[k]=v
    archive(risk_file(tag,m),out,True)
def run(tags):
    for tag in tags:
        all0=[];all1=[];all2=[]
        for m in (2,3,4):
            cost,case,rec=score_one(tag,m)
            all0.extend(cost);all1.extend(case);all2.extend(rec)
        write(f'path_{tag}_cost',all0)
        write(f'path_{tag}_paired',all1)
        write(f'path_{tag}_repeat',all2)
        print(tag,'done',flush=True)
    for label,names in POOLED.items():
        if set(names)<=set(tags):
            for m in (2,3,4):merge(label,m)
if __name__=='__main__':run(sys.argv[1:]or SCENES)
