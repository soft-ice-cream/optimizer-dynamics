"""Reproduce prior networks on individual observations, never on hidden targets."""
from rotorx_audio_pre import *
from rotorx_pre import old, convert, visible
from rotorx_score import infer,weights_file,SOURCE,get_source_stack,stack_predict
from rotorx_time_score import ARCHIVE_SEEDS
from functools import lru_cache
import torch
torch.set_num_threads(1)
sys.path.insert(0,str(ORIG))
from coordinates import canonical
from projection import Projection
from wrapped import Joint
from nets import Memory
sys.path.pop(0)
OPTIONS={'original':('proj','jointgru','blend','raw','aligned','selection'),'shared':('shared_proj',)}
def dest(name):return CACHE/f'audio_previous_{name}.npz'
@lru_cache(None)
def legacy(k,seed):
    source=ORIG/'weights'/f'{k}_{seed}'
    cfg=json.loads(source.with_suffix('.json').read_text())
    kind=cfg['kind']
    cl=Projection if kind.startswith('proj')else Joint if kind.startswith('joint')else Memory
    model=cl(kind,cfg['width'])
    model.load_state_dict({n:torch.from_numpy(t)for n,t in load(source.with_suffix('.npz')).items()})
    model.eval()
    return model
@torch.inference_mode()
def previous(h,x,m,prior=True):
    v={}
    for frame,keys in OPTIONS.items():
        ph,ref,r=canonical(h,x,m,HORIZONS,which=frame)
        z=old.encode(ph,ref,k=m)
        if frame=='original':
            y=unit(h[:,:,1]);u=unit(h[:,:,0]);L=y*u.conj()**m
            matrix=np.concatenate([np.broadcast_to(y[:,None,-3:-1],(len(y),len(T),2)),convert(z['cand'])],axis=2)
            beta=load(ORIG/'weights'/'ridge.npz')['wide_cv']
            v['wide_cv_clip']=bound(np.sum(matrix*beta[None],axis=-1))[None]
            v['velocity']=(y[:,[-1]]*char(dyn.velocity(y)[:,None]*(T-H+1)))[None]
            v['hold']=np.broadcast_to(y[:,[-1]],x.shape)[None]
            v['transport']=(L.mean(1,keepdims=True)*unit(x)**m)[None]
            v['last']=(L[:,[-1]]*unit(x)**m)[None]
        batch={key:torch.from_numpy(p)for key,p in z.items()}
        for k in keys:
            v[k]=np.stack([convert(legacy(k,s)(batch).numpy()).astype(complex)*r for s in ARCHIVE_SEEDS])
    if prior:
        data=visible(h,x,m,arms=('half',))
        for k in ('canon','half','harmonic'):
            v['source_'+k]=np.stack([infer(data,load(weights_file(k,s)))for s in SOURCE])
        v['source_stack']=stack_predict(data,get_source_stack())[None]
        v['spectral0']=data['spec'][None,:,:,1]
    if not all(np.isfinite(a).all()for a in v.values()):raise ArithmeticError
    return v
def verify():
    rows=[]
    for m in (2,3,4):
        name='sol'+str(m)
        d=sample('sol',m,True);ids=np.arange(0,len(d['ids']),29)
        archive0=load(ORIG/'results'/'scores'/(name+'_main.npz'))
        archive1=load(SAVE/(name+'_source.npz'))
        h=d['hist'][ids];r=d['ref'][ids]
        v=previous(h,r,m)
        b=r.copy();b[:,1:]=0.
        values=previous(h,b,m)
        for k,p in v.items():
            if k.startswith('source_')or k=='spectral0':
                key=k.removeprefix('source_')
                ref=archive1['risk_'+key][:,np.searchsorted(archive1['records'],d['note'][ids])]
            elif k=='last':ref=archive0['loss_local'][:,ids]
            elif 'loss_'+k in archive0:ref=archive0['loss_'+k][:,ids]
            else:raise KeyError(k)
            leak=abs(p[:,:,0]-values[k][:,:,0]).max()
            err=float(abs(abs(p-d['target'][ids])**2-ref).max())
            rows.append(dict(m=m,key=k,err=err,leak=leak))
            assert err<1.e-5 and leak<1.e-5,(m,k,err,leak)
    write('audio_archive',rows)
    print('archive',max(x['err']or 0. for x in rows),max(x['leak']for x in rows),flush=True)
def prepare(name):
    if dest(name).exists():return
    t=time.perf_counter()
    d=sample(name[:-1],int(name[-1]))
    obs=[previous(d['hist'][j],d['ref'][j],d['m'])for j in parts(len(d['ids']),384)]
    values={k:np.concatenate([v[k]for v in obs],axis=1)for k in obs[0]}
    archive(dest(name),values)
    print(name,len(d['ids']),round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    verify()
    for name in sys.argv[1:]or TARGET:prepare(name)
