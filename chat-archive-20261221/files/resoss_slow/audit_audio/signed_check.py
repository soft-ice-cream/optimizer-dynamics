"""Post-hoc signed-zero sensitivity. Only fixed weights; no refitting or model selection."""
from verify import HERE,PhaseMemory,scalar,input_arrays,macro,torch,np,json,study,ROOT
from inference import prepare,forward
@torch.inference_mode()
def inspect(tag):
    with np.load(ROOT/'data'/f'{tag}.npz') as f:ds=dict(f)
    h,x=input_arrays(ds)
    zmask=(h==0).any((1,2))|(x==0).any(1)
    stats=dict(n=len(h),zero_history=int((h==0).any((1,2)).sum()),zero_reference=int((x==0).sum()),affected_inputs=int(zmask.sum()))
    for name in ('proj','shared_proj'):
        nets=[PhaseMemory(name,s) for s in study.SEEDS]
        basic=prepare(h,x,frame=nets[0].frame)
        ref=[forward(m.net,basic) for m in nets]
        org=np.asarray([macro(y,ds) for y in ref])
        stat=dict(original=float(org.mean()),by_seed=org.tolist(),cases={})
        for r,i,sign in [(0.,0.,'++'),(-0.,0.,'-+'),(0.,-0.,'+-'),(-0.,-0.,'--')]:
            hh,xx=h.copy(),x.copy()
            hh[hh==0]=complex(r,i);xx[xx==0]=complex(r,i)
            assert np.array_equal(hh,h) and np.array_equal(xx,x)
            if zmask.any():
                ready=prepare(hh,xx,frame=nets[0].frame)
                result=[forward(m.net,ready) for m in nets]
            else:result=ref
            delta=abs(np.asarray(result)-np.asarray(ref))
            assert not np.any(delta[:,~zmask])
            vals=np.asarray([macro(y,ds) for y in result])
            stat['cases'][sign]=dict(macro=float(vals.mean()),mean_change=float((vals-org).mean()),
                 max_seed_change=scalar(vals-org),by_seed=vals.tolist(),max_prediction_delta=scalar(delta),
                 n_changed_gt_1e6=int((delta>1.e-6).any((0,2)).sum()))
        stats[name]=stat
        print(tag,stats['n'],stats['zero_history'],stats['zero_reference'],name,stat['original'],
            max(abs(x['mean_change']) for x in stat['cases'].values()),max(x['max_prediction_delta'] for x in stat['cases'].values()),flush=True)
    return stats
if __name__=='__main__':
    assert not torch.cuda.is_available()
    data={k:inspect(k) for k in ('sol2','electronic2','synthetic2','revisited2','blind2')}
    (HERE/'posthoc_signed.json').write_text(json.dumps(dict(posthoc=True,seeds=study.SEEDS,sets=data),indent=2),encoding='utf8')
