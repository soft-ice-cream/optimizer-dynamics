"""Evaluate fixed, single-model risks. Outcomes are separated before calling any predictor."""
from train import *
from inference import forward,framing
from interventions import intervention,intervene
from coordinates import canonical,rotated,shifts
from physics.generate import read_phys
from audio_data import DATA
from baselines import design,apply_ridge
from study import models,freeze,cohort,all_jobs
from collections import defaultdict
import gc,hashlib
SCORES=OUT/'scores'
SCORES.mkdir(exist_ok=True)
def dataset(tag):
    if tag in ('test','stress','physdev'):return read_phys('dev' if tag=='physdev' else tag)
    if tag=='vibrato2':
        with np.load(WORK/'vibrato2.npz') as f:return dict(f)
    return read(tag)
def source(tag):
    return 'phys' if tag in ('test','stress','physdev') else 'rotor' if tag.startswith('rotor') else 'audio'
def sample(tag,gaps,case):
    ds=dataset(tag)
    k=2 if source(tag)=='phys' else int(tag[-1])
    history,ref=input_arrays(ds,gaps)
    z=ds['z'][:,LENGTH-1+np.array(gaps),1].astype(np.complex128)
    y=unit(z)
    transform=np.ones_like(y)
    if case=='bin':
        w=shifts(ds['pitch'],44100 if tag.startswith('sol') else 16000)
        history,ref,transform=rotated(history,ref,w,k,gaps)
    metadata={key:v for key,v in ds.items() if key not in ('z','source')}
    if tag=='sol2':metadata['tuned']=read('hann2')['tuned']
    if source(tag)=='phys':
        with np.load(WORK/f"hidden_{'dev' if tag=='physdev' else tag}.npz") as f:
            metadata.update({name:f[name] for name in ('shared','nonlinear')})
            clean=unit(f['clean'][:,LENGTH-1+np.array(gaps),1].astype(complex))
    else:clean=None
    hist=unit(history.astype(complex))
    q=hist[:,:,1]*hist[:,:,0].conj()**k
    metadata.update(coherence=abs(q.mean(1)).astype('f'),silent_ref=abs(ref)==0,silent_y=abs(z)==0)
    return history,ref,k,transform,y,clean,z,metadata
def classical(history,ref,k,gaps,physical):
    # The entire unavailable channel is zeroed before feature engineering.
    z=np.zeros((len(history),LENGTH+max(gaps),2),complex)
    z[:,:LENGTH]=history;z[:,LENGTH-1+np.array(gaps),0]=ref
    X,res=design({'z':z},k,gaps)
    weights_file='phys_ridge' if physical else 'ridge'
    with np.load(WEIGHTS/(weights_file+'.npz')) as params:
        keys=['own','v3','wide','history','carrier'] if physical else ['own_cv','v3','v3_cv','wide_cv','history_cv','carrier_cv']
        for key in keys:
            w=params[key]
            if tuple(gaps)!=tuple(GRID):
                assert tuple(gaps)==(3,6)
                w=.5*(w[[1,2]]+w[[2,3]])
            p=apply_ridge(X[key.removesuffix('_cv')],w)
            res[key]=p
            # Output clipping is permitted for learned models, include the same option for both ridges.
            if key in ('v3','wide_cv','wide'):res[key+'_clip']=p/np.maximum(abs(p),1.)
    res['zero']=np.zeros_like(ref,dtype=complex)
    return res
def label_info(name):
    key=name.removeprefix('phys_')
    with (WEIGHTS/f'{name}_{SEEDS[0]}.json').open() as f:kind=json.load(f)['kind']
    return framing(key),mode(kind),intervention(key),kind
def score(tag,case='main',subset=None,device=DEVICE,save=True):
    source_name=source(tag)
    phys=source_name=='phys'
    gaps=(3,6) if case=='gaps' else GRID
    h,x,k,r,y,clean,z,out=sample(tag,gaps,case)
    wscale=norm_amp(h[:,:,1].astype(complex))/norm_amp(h[:,:,0].astype(complex))
    amplitude=wscale*abs(x)
    labels=defaultdict(list)
    angled=defaultdict(list);raw=defaultdict(list);latent=defaultdict(list)
    diagnosis=defaultdict(list)
    track=['proj','blend','selection','raw','aligned','jointgru','wide_cv_clip','v3_clip',
           'self','noref_self','factor_proj','shared_proj','separate_aligned','proj_base',
           'local','transport','velocity','hold','zero','projphase','projnodrift']
    def add(name,pred):
        p=pred*r.conj()
        assert p.shape==y.shape and np.isfinite(p).all()
        labels[name].append((abs(p-y)**2).astype('f'))
        if name in track:
            raw[name].append((abs(amplitude*p-z)**2).mean(1))
            angled[name].append((abs(unit(p)-y)**2).mean(1))
        if clean is not None:latent[name].append((abs(p-clean)**2).mean(1))
    for name,pred in classical(h,x,k,gaps,phys).items():add(name,pred)
    groups=defaultdict(list)
    for name in (models(tag,case) if subset is None else subset):
        frame,variant,cut,kind=label_info(name)
        groups[frame,variant].append((name,kind,cut))
    for (frame,variant),series in groups.items():
        p,q,undo=canonical(h,x,k,gaps,which=frame)
        encoded=encode(p,q,gaps,k,phase_only=variant=='phase',wrong=variant=='wrong')
        for name,kind,cut in series:
            d=intervene(encoded,cut)
            batch={s:tensor(d[s],device) for s in names(kind)}
            inspect=name==('phys_proj' if phys else 'proj')
            for s in SEEDS:
                net=load(f'{name}_{s}',device)
                pred=forward(net,(batch,undo),details=inspect)
                if inspect:
                    add('proj_base',pred['base'])
                    diagnosis['value'].append(pred['value'])
                    m=pred['frame_moments']
                    b,a,c=m[:,:,0],m[:,:,1],m[:,:,2]
                    diagnosis['predicted_q'].append(abs(c))
                    diagnosis['variance_x'].append(np.maximum(1.-abs(a)**2,0.))
                    diagnosis['gain_magnitude'].append(abs(pred['frame_gain']))
                    bound=(1.-abs(a)**2)*(1.-abs(b)**2)
                    diagnosis['cov_clip'].append(abs(c-b*a.conj())**2>bound+1.e-6)
                    pred=pred['pred']
                add(name,pred)
            del batch,d,net
        del encoded
        gc.collect()
    out.update(h=np.asarray(gaps),seeds=np.asarray(SEEDS),order=k,models=np.array(list(labels)),target_energy=(abs(z)**2).mean(1))
    for name,t in labels.items():out['loss_'+name]=np.asarray(t,'f')
    for prefix,bag in [('angle',angled),('amp',raw),('clean',latent),('diag',diagnosis)]:
        for name,t in bag.items():out[prefix+'_'+name]=np.mean(t,axis=0,dtype=float).astype('f')
    if save:
        file=SCORES/(tag+'_'+case+'.npz')
        np.savez_compressed(file,**out)
        print(file.name,'rows',len(y),'methods',len(labels),round(file.stat().st_size/1e6,2),'MB',flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('blocks',nargs='+',choices=['physics','audio','rotor','extra','smoke'])
    p.add_argument('--device',default=DEVICE)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--only',nargs='+')
    args=p.parse_args()
    for block in args.blocks:
        if block=='smoke':
            for tag,case in [('dev2','main'),('dev2','gaps'),('dev2','bin'),('physdev','main')]:
                chosen=['proj','factor_proj','raw','jointgru','projwrong','projphase'] if tag=='dev2' else ['phys_proj','phys_raw','proj']
                d=score(tag,case,chosen,args.device,False)
                w=weights(d['ids'],d['note'])
                for name in chosen:
                    observed=np.mean(d['loss_'+name].mean(2)*w[None],axis=1)
                    if case=='main':
                        check=np.array([json.loads((WEIGHTS/f'{name}_{s}.json').read_text())['dev'] for s in SEEDS])
                        if tag=='dev2' or name.startswith('phys_'):assert np.max(abs(observed-check))<3.e-5
                    print(tag,case,name,round(float(observed.mean()),6))
            continue
        freeze(block,True)
        for tag,case in all_jobs(block):
            if args.only and tag not in args.only:continue
            if args.resume and (SCORES/f'{tag}_{case}.npz').exists():continue
            score(tag,case,device=args.device)
