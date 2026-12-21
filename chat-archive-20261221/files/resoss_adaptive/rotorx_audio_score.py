"""Freeze all visible predictions, then open the disjoint target coefficients."""
from rotorx_audio_joint_train import *
from rotorx_audio_model import NN
from rotorx_audio_pre import HYPOTHESES
def output(name):return SAVE/f'audio_{name}.npz'
def predictions(name,d):
    core=load(file(name))
    present=abs(d['ref'])>0.
    earlier=load(CACHE/f'audio_previous_{name}.npz')
    models=dict(**earlier)
    for k in NN:
        models['A_'+k]=np.stack([direct(core,load(parameters(k,seed)))for seed in SEEDS])
    for k in ('legacy',*HYPOTHESES):
        reg=static_predict(core,load(parameters(k,0)))
        if k+'_prior'in core:reg['mix']=core[k+'_prior']
        for key,p in reg.items():models['A_'+k+'_'+key]=p[None]
    diag={}
    for k in FIT_ARMS:
        arm=k.removesuffix('_only')
        info=fetch(name,arm)
        assert np.array_equal((abs(d['hist'])>0).all((1,2)),info['active'])
        z=compose(core,info)
        vals=[];mass=[]
        for seed in SEEDS:
            model=load(param(k,seed))
            assert int(model['seed'])==seed and str(model['method'])==k
            p,w=direct(z,model,True)
            vals.append(p)
            mass.append(w[:,:,20:-1].sum(axis=2))
        models['P_'+k]=np.stack(vals)
        diag['mass_'+k]=np.mean(mass,axis=0).astype('f')
        if k==arm:
            model=load(param(k,0))
            reg=static_predict(z,model)
            reg.update(trained_prior(info,model))
            for key,p in reg.items():models['P_'+k+'_'+key]=p[None]
    for k,v in models.items():
        if not np.isfinite(v).all()or v.shape[1:]!=present.shape or v.shape[0]not in (1,5):raise ArithmeticError(k)
        models[k]=np.where(present[None],v,0.)
    return models,diag
def score(name):
    t=time.perf_counter()
    pre=sample(name[:-1],int(name[-1]))
    pred,mass=predictions(name,pre)
    samples=sample(name[:-1],int(name[-1]),True)
    for key in ('ids','note','hist','ref','pitch'):assert np.array_equal(pre[key],samples[key])
    y=samples['target'];power=samples['power']
    out=dict(ids=pre['ids'],records=pre['note'],pitch=pre['pitch'],power=power,
             active=abs(pre['ref'])>0.,order=int(name[-1]),grid=HORIZONS,
             history=(abs(pre['hist'])>0.).all((1,2)),**mass)
    for k in ('origin','family','vibrato','type'):
        if k in pre:out[k]=pre[k]
    assert len(set(out['records']))==len(y)
    for key,p in pred.items():
        risk=abs(p-y)**2
        if not np.isfinite(risk).all():raise ArithmeticError
        out['risk_'+key]=risk.astype('f')
    archive(output(name),out,True)
    print(name,len(y),len(pred),round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]or TARGET:score(name)
