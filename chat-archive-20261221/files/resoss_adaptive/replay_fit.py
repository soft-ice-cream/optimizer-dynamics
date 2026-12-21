"""Paired observation-only graph experiment. One archive per model and test."""
from replay_plan import *
import replay_arch as arch
import replay_learn as learn
from period_store import dump,load
from graphnet import torch
def config(u,i,mode):
    return MODELS/f'{u:02d}_{i}_{mode}.npz'
def scorefile(u,i):
    return SCORES/f'{u:02d}_{i}.npz'
def restore(u,i,mode):
    if mode=='vector':
        import graphnet
        net=graphnet._make('vector',25,24,.25,0)
    else:net=arch.Residual(25)
    r=load(config(u,i,mode))
    if int(r['seed'])!=base(u,i)+20000:raise ValueError('Model mismatch')
    net.load_state_dict({k:torch.from_numpy(np.asarray(r['weights'][k])) for k in net.state_dict()})
    return net.eval()
def fit(u,i,path,mode):
    seed=base(u,i)+20000
    data=learn.loadpath(path/(('wave'if mode=='vector'else mode)+'.npz'))
    if mode=='vector':net=learn.fit(data,seed,steps=240)
    else:net=arch.learn(data,seed)
    d={k:w.detach().numpy() for k,w in net.state_dict().items()}
    dump(config(u,i,mode),dict(weights=d,kind=mode,seed=seed))
    return restore(u,i,mode)
def test(u,i,models,testset):
    t10=testset==4
    data=learn.loadpath(folder(u,i)/('test10.npz' if t10 else 'test.npz'))
    outcome=data[-1].numpy()
    scores={'mmse':learn.predict(None,data),'bp':arch.fixed(data)}
    for mode,net in models.items():scores[mode]=learn.predict(net,data)
    if testset==3:scores['nominal']=learn.predict(restore(u,1,'real'),data)
    vals=[];curves=[]
    for mode,p in scores.items():
        if not np.isfinite(p).all():raise ArithmeticError('Nonfinite output')
        v=learn.metrics(outcome,p)
        loss=np.logaddexp(0.,np.where(outcome>0.,-p,p)).mean(1)
        vals.append(list(v.values()));curves.append(loss)
        assert abs(loss.mean()-v['loss'])<1.e-10
    dump(scorefile(u,testset),dict(u=u,index=testset,seed=base(u,i),methods=np.array(list(scores)),
           names=np.array(list(v)),matrix=np.array(vals),loss=np.stack(curves,axis=1),
           labels=outcome[:64],peek=np.stack([p[:64]for p in scores.values()],axis=-1)))
def run(worker=0,total=1):
    assert 0<=worker<total
    for u,i in CASES:
        if u%total!=worker:continue
        path=folder(u,i)
        if not (path/'complete.json').exists():continue
        if i==3 and not config(u,1,'real').exists():continue
        if scorefile(u,i).exists() and (i!=1 or scorefile(u,4).exists()):continue
        ref=json.loads((path/'complete.json').read_text(encoding='utf8'))
        assert int(ref['seed'])==base(u,i)
        current=None
        for mode in MODES:
            with np.load(path/(mode+'.npz'))as d:
                if current is None:current=d['target']
                elif not np.array_equal(current,d['target']):raise ValueError('Graph mismatch')
        start=time.perf_counter()
        models={}
        for mode in [*MODES,'vector']:
            models[mode]=restore(u,i,mode)if config(u,i,mode).exists() else fit(u,i,path,mode)
        test(u,i,models,i)
        if i==1:test(u,i,models,4)
        print(u,i,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
