"""Post-protocol sensitivity to full shuffled epochs versus sampling with replacement."""
from crossdyn_fit import *
from crossdyn_base import leg,reference,grid
from scipy.special import logsumexp
from scipy.stats import ttest_1samp
from paired_stats import adjust

METHODS=(MAIN,'mix','mix_large')
EPOCHS=ROOT/'crossdyn_epoch_models'
def run():
    import torch
    torch.set_num_threads(1)
    for law,u in cases(False):
        dst=path(EPOCHS,law,u)
        if dst.exists():continue
        d=load(path(CACHE,law,u))
        s=seed(law,u)+5000
        out=dict(seed=s,law=law,u=u)
        for j,name in enumerate(METHODS):
            key,n,steps=spec(name)
            model=fit(select(d['train'],n),key,s,steps=steps,batch_mode='permutation')
            if len(np.unique(epoch_indices(n,steps,int(model['bs']),s+1)))!=n:raise ArithmeticError('Missing training data')
            out['net'+str(j)]=model
        dump(dst,out)
        print(law,u,flush=True)
def report():
    rows=[];diff=[]
    for law,u in cases(False):
        d=load(path(CACHE,law,u))
        s=seed(law,u)+5000
        model=load(path(EPOCHS,law,u))
        assert int(model['seed'])==s
        test=d['test']
        pred=load(path(OUTPUTS,law,u))
        base=pred['stats'][names(law).index('grid'),0]
        posterior=reference(test['obs'],law)
        truth=leg(test['theta']/AMP)
        standard=restore(law,u)
        def gain(cfg):
            c=predict(test['features'],cfg)
            val=(truth*c).sum(1)-logsumexp(posterior+c@leg(grid(48)[0]).T,axis=1)
            return base+val.mean()
        for j,name in enumerate(METHODS):
            m=model['net'+str(j)]
            key,n,steps=spec(name)
            assert str(m['batch_mode'])=='permutation' and int(m['n'])==n and str(m['key'])==key
            sampled=np.random.default_rng(s+1).integers(n,size=(steps,int(m['bs'])))
            old=gain(standard[name])
            err=abs(old-pred['stats'][names(law).index(name),0])
            assert err<1.e-10
            rows.append(dict(law=law,u=u,key=name,seen=len(np.unique(sampled)),n=n,
                             standard=old,permutation=gain(m),err=err))
        print(law,u,flush=True)
    for law in LAW:
        def get(name):return np.array([r['permutation']for r in rows if r['law']==law and r['key']==name])
        for key in METHODS[1:]:
            v=get(MAIN);w=get(key)
            z=v-w
            mid,lo,hi=ci(z)
            diff.append(dict(law=law,key=key,method=v.mean(),baseline=w.mean(),mean=mid,low=lo,high=hi,
                             wins=int((z>0.).sum()),p=ttest_1samp(z,0.).pvalue,primary=1,holm=''))
    assert adjust(diff)==6
    save('crossdyn_epoch',rows);save('crossdyn_epoch_summary',diff)
    for r in diff:print(r['law'],r['key'],r['mean'],r['holm'])
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:run()
