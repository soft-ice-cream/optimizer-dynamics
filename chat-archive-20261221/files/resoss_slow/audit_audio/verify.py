"""Read only dev2 and saved weights. CPU audit; no fitting, no confirmation cohorts."""
from probe import *
import argparse, json, hashlib
from torch.nn import functional as F
from train import param_count
import baselines, audio_data, study
from nets import OscLayer
HERE=Path(__file__).resolve().parent
W=ROOT/'weights'
def scalar(x):return float(np.max(abs(x)))
def ytrue(ds):
    a=ds['z'][:,11+np.asarray(GRID),1].astype(complex)
    return a/np.where(abs(a)>0,abs(a),1.)
def macro(y,ds):
    val=(abs(y-ytrue(ds))**2).mean(1)
    ids=ds['ids']
    assert len(set(ds['note']))==len(ids)
    return float(np.mean([np.mean(val[ids==g]) for g in sorted(set(ids))]))
def leak(ds):
    h,x=input_arrays(ds)
    z=ds['z'].copy()
    keep=np.zeros(z.shape[1:],bool)
    keep[:12,:]=True;keep[11+np.asarray(GRID),0]=True
    z[:,~keep]=np.nan+1j*np.nan
    dirty={'z':z}
    h2,x2=input_arrays(dirty)
    assert np.array_equal(h,h2) and np.array_equal(x,x2)
    assert not np.shares_memory(h2,z) and not np.shares_memory(x2,z)
    assert np.array_equal(h,ds['z'][:,:12]) and np.array_equal(x,ds['z'][:,[12,13,15,19],0])
    d1,d2=encode(h,x),encode(h2,x2)
    assert set(d1)==set(d2)
    assert all(np.array_equal(d1[k],d2[k]) for k in d1)
    assert all(np.isfinite(d1[k]).all() for k in d1)
    assert all(int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5==0 for s in ds['ids'])
    assert np.all(ds['start']==4)
    b1,b2=baselines.predict(ds),baselines.predict(dirty)
    assert all(np.array_equal(b1[k],b2[k]) for k in b1)
    errs={}
    for j in range(4):
        poisoned=ds['z'].copy()
        poisoned[:,11+np.delete(np.asarray(GRID),j),0]=np.nan
        # Other query phases may be required to be finite by the schema; use arbitrary valid but unrelated values.
        poisoned=np.nan_to_num(poisoned,nan=17.)
        test=baselines.predict({'z':poisoned})
        errs[j]=max(scalar(b1[k][:,j]-test[k][:,j]) for k in b1)
    assert max(errs.values())<1.e-12
    expected=json.loads((W/'ridge.json').read_text())
    scores={s:macro(b1[s],ds) for s in expected}
    db=max(abs(scores[s]-expected[s]['dev']) for s in expected)
    assert db<5.e-7,db
    clipped={s:macro(b1[s]/np.maximum(1.,abs(b1[s])),ds) for s in expected}
    assert all(clipped[s]<=scores[s]+1.e-10 for s in expected)
    weight=weights(ds['ids'],ds['note'])
    wav=[]
    for fs in (16000,44100):
        n=round(.064*fs)
        t=np.arange(n*24)/fs
        wave=np.sin(2*np.pi*440*t)+.6*np.cos(2*np.pi*880*t+.12)
        a,r=audio_data.extract(wave,fs,69)
        z=audio_data.frame(a,r,2,4)
        assert z is not None
        u=wave.copy()
        u[16*n:]=0.
        c,q=audio_data.extract(u,fs,69)
        zc=audio_data.frame(c,q,2,4)
        assert zc is not None and np.array_equal(z[:12],zc[:12])
        qbin=round(880*n/fs)
        v=wave.copy()
        v[16*n:17*n]+=.19*np.cos(2*np.pi*qbin*np.arange(n)/n+.28)
        b,r2=audio_data.extract(v,fs,69)
        zz=audio_data.frame(b,r2,2,4)
        assert scalar(zz[:,0]-z[:,0])<1.e-12
        assert scalar(zz[:,1]-z[:,1])>.18
        # Increasing future signal cannot rescue a history with an absent second harmonic.
        fake=a.copy();fake[4:16,1]=0.;fake[16:,1]*=10000.
        assert audio_data.frame(fake,r,2,4) is None
        wav.append(dict(sr=fs,visible_delta=scalar(zz[:,0]-z[:,0]),missing_delta=scalar(zz[:,1]-z[:,1])))
    return dict(rows=len(h),ids=len(set(ds['ids'])),notes=len(set(ds['note'])),query_zeros=int((x==0).sum()),
        target_zeros=int((ytrue(ds)==0).sum()),poisoned_positions_per_row=int((~keep).sum()),encoded_arrays=len(d1),
        all_inputs_and_features_bitwise_equal=True,all_classical_predictions_bitwise_equal=True,
        ridge_dev_max_abs_error=db,ridge=scores,ridge_disk=clipped,baseline_query_max=max(errs.values()),
        equal_weight_error=float(max(abs(float(weight[ds['ids']==g].astype(float).sum())-len(h)/len(set(ds['ids']))) for g in set(ds['ids']))),
        dft=wav)
def recurrence():
    torch.manual_seed(9401)
    net=PhaseMemory('linoss').net.double()
    rows=[]
    for layer_idx,layer in enumerate(v for v in net.modules() if isinstance(v,OscLayer)):
        for size in (1,12,37):
            x=torch.randn((3,size,len(layer.angle)),dtype=torch.float64,requires_grad=True)
            hidden=[]
            hook=layer.read.register_forward_pre_hook(lambda mod,args:hidden.append(args[0]))
            convolved=layer(x)
            hook.remove()
            u=layer.norm(x);drive=layer.drive(u)
            dt=.5;omega=.025+3.*layer.angle.sigmoid()
            stiff=2*(1-omega.cos())/dt**2
            y=torch.zeros_like(x[:,0]);v=torch.zeros_like(y)
            track=[]
            for b in drive.unbind(1):
                v=v+dt*(b-stiff*y)
                y=y+dt*v
                track.append(y)
            rec=torch.stack(track,1)
            out=x+layer.glu(F.gelu(layer.read(rec)+layer.skip*u))
            q=torch.randn_like(out)
            def grad(value):return torch.autograd.grad((q*value).sum(),(x,layer.angle,layer.drive.weight))
            errors=dict(state=(rec-hidden[0]).abs().max().item(),block=(out-convolved).abs().max().item(),
                        derivative=max((a-b).abs().max().item() for a,b in zip(grad(convolved),grad(out))))
            short=max(1,size//2)
            errors['prefix']=(layer(x[:,:short])-convolved[:,:short]).abs().max().item()
            assert max(errors.values())<1.e-8,(layer_idx,size,errors)
            rows.append(dict(layer=layer_idx+1,steps=size,**errors))
    assert len(rows)==6
    return rows
def choose_models(extra):
    return study.AUDIO+(study.EXTRA if extra else [])
def weight_list(extra):
    return [(name,seed) for name in choose_models(extra) for seed in study.SEEDS
            if (W/f'{name}_{seed}.json').is_file() and (W/f'{name}_{seed}.npz').is_file()]
@torch.inference_mode()
def checkpoint(ds,models):
    h,x=input_arrays(ds)
    cache={}
    rows=[]
    for name,seed in models:
        meta=json.loads((W/f'{name}_{seed}.json').read_text())
        runtime=PhaseMemory(name,seed,'cpu')
        net=runtime.net
        assert meta['params']==param_count(net)
        cfg=(runtime.frame,mode(net.kind),runtime.cut)
        if cfg not in cache:
            cache[cfg]=prepare(h,x,frame=runtime.frame,variant=mode(net.kind),cut=runtime.cut)
        pred=forward(net,cache[cfg])
        assert scalar(pred)<=1.+1.e-5,name
        score=macro(pred,ds)
        error=abs(score-meta['dev'])
        if error>2.e-5:print('replay deviation above 2e-5',name,seed,error,flush=True)
        assert np.isfinite(error) and (error<3.e-5 if name in study.AUDIO else error<1.e-4),(name,seed,error)
        rows.append(dict(name=name,seed=seed,params=meta['params'],epochs=meta['epochs'],lr=meta['lr'],width=meta['width'],
                         best=meta['best'],recomputed=score,recorded=meta['dev'],abs_error=error))
    return rows
@torch.inference_mode()
def dependence(ds,models):
    h,x=input_arrays(ds)
    h,x=h.astype(complex),x.astype(complex)
    rnd=np.random.default_rng(3901)
    offset=np.exp(1j*rnd.uniform(-3,3,size=x.shape))
    rows=[]
    for name,seed in models:
        fn=PhaseMemory(name,seed)
        ref=fn(h,x)
        sep=[];tweaks=[];larger=[]
        for j,gap in enumerate(GRID):
            sep.append(scalar(ref[:,j]-fn(h,x[:,[j]],(gap,))[:,0]))
            altered=(rnd.normal(size=x.shape)+1j*rnd.normal(size=x.shape))*35
            altered[:,j]=x[:,j]
            tweaks.append(scalar(ref[:,j]-fn(h,altered)[:,j]))
            y=fn(h,np.column_stack([altered,altered[:,j]]),(*GRID,gap))
            larger.append(scalar(y[:,-1]-ref[:,j]))
        order=[2,0,3,1]
        p=fn(h,x[:,order],tuple(GRID[j] for j in order))
        perm=scalar(ref[:,order]-p)
        changed_h=h.copy();changed_x=x.copy()
        changed_h[1::2]=0.;changed_x[1::2]=12.+3j
        rr=fn(changed_h,changed_x)
        other=scalar(rr[::2]-ref[::2])
        rec=dict(name=name,independent=max(tweaks),single=max(sep),duplicate=max(larger),permute=perm,
                 other_rows=other)
        assert max(v for k,v in rec.items() if k!='name')<5.e-5,rec
        rec.update(seed=seed,rows=len(h))
        if name.startswith('noref_'):
            rec['ref_phase_delta']=scalar(ref-fn(h,x*offset))
            assert rec['ref_phase_delta']<1.e-5,rec
        if name=='proj':
            a=fn(h,x,details=True);b=fn(h,x*offset,details=True)
            rec['moment_phase_delta']=scalar(a['frame_moments']-b['frame_moments'])
            rec['value_phase_delta']=scalar(a['value']-b['value'])
            assert max(rec['moment_phase_delta'],rec['value_phase_delta'])<1.e-5
        blank=fn(np.zeros_like(h),np.zeros_like(x))
        assert np.isfinite(blank).all() and scalar(blank)<1.e-6
        if fn.net.kind.startswith('proj'):
            z=fn(h,np.zeros_like(x),details=True)
            rec['silent_base_delta']=scalar(z['pred']-z['base'])
            assert rec['silent_base_delta']<1.e-6,rec
        rows.append(rec)
        if len(rows)%30==0:print('query progress',len(rows),len(models),flush=True)
    return rows
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extra',action='store_true')
    a=p.parse_args()
    assert not torch.cuda.is_available()
    models=weight_list(a.extra)
    ds=load_development()
    result=dict(cpu=True,threads=torch.get_num_threads(),torch=str(torch.__version__),numpy=np.__version__,seed=study.SEEDS,
                data_sha256=hashlib.sha256((ROOT/'data'/'dev2.npz').read_bytes()).hexdigest())
    result['input']=leak(ds)
    print('inputs',result['input']['rows'],result['input']['ridge_dev_max_abs_error'])
    result['recurrence']=recurrence()
    print('recurrence',max(v['derivative'] for v in result['recurrence']))
    result['checkpoint']=checkpoint(ds,models)
    result['missing']=[f'{n}_{s}' for n in choose_models(a.extra) for s in study.SEEDS if (n,s) not in models]
    print('checkpoints',len(models),max(row['abs_error'] for row in result['checkpoint']),len(result['missing']),'pending')
    if not a.extra:assert not result['missing'],result['missing']
    result['query']=dependence(ds,models)
    print('query',len(result['query']),{k:max(row[k] for row in result['query']) for k in ['single','independent','duplicate','permute','other_rows']})
    (HERE/('checks_extra.json' if a.extra else 'checks.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':main()
