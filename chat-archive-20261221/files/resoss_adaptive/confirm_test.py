"""Independent direct observations and paired test blocks; no shrinkage tuning here."""
from confirm_fit import *
from learn_eval import forward,LEARN
from gaussian import predict_filter
from collections import defaultdict
from scipy.stats import t as student
CASES_TEST=('std','stress')
NT=65536
BLOCK=512
OLD_ARMS=('avg','band','d3','raw')
def test_blocks(tag,n=NT):
    base=34000000+100000*CASES_TEST.index(tag)
    for b in range(n//BLOCK):
        x,m=levels.sample(BLOCK,base+100*b,tag=='stress','raw',None,.06)
        c,_,p=real_predict(x,'coarse',.06,True)
        z=features(x,c,transform(x,m))
        z['past']=x
        yield z
def direct(z,u):
    d,g=u.transpose(2,0,1)
    a,b,c=z['y'].transpose(2,0,1)
    assert np.max(abs(a.conj()*b-c))<1.e-11
    return (abs(d+g*a-b)**2).mean(0)
def adapter_bank():
    ms=scales()
    elements=[]
    for r in table('adapt_index'):
        n,j=int(r['n']),int(r['rep'])
        name=r['method']
        with np.load(CAL/f'{n}_{name}_{j}.npz') as z:
            w=z['w'] if n!=8192 else [z[f'arr_{i}'] for i in range(6)]
            l=float(z['scale'])
        assert l==float(r['lam'])
        elements.append((n,j,name,l,w))
    assert len(elements)==R_SMALL*6+R_LARGE*3
    grus=[]
    for m in OLD_ARMS:
        for j in range(R_LARGE):
            with np.load(LEARN/f'{j}_{m}_wall.npz') as npz:grus.append((m,j,dict(npz)))
    return ms,elements,grus
def score_all(z,params):
    ms,elems,grus=params
    x=z['past'];a=z['base']
    yield 'filter24',0,direct(z,a)
    for mode in ['std','coarse','generic']:
        y=predict_filter(x,mode)[0]
        yield {'std':'angular72','coarse':'angular24','generic':'generic'}[mode],0,direct(z,y)
    yield 'filter72',0,direct(z,real_predict(x,'std',.06,True)[0])
    xx=ann.norm(z['x'],ms)
    for n,j,name,l,w in elems:
        pred=out(xx,w) if n==8192 else ridge_pred(w,z['x'],ms)
        if name=='direct':
            yield f'{n}_direct',j,direct(z,pred)
        else:
            yield f'{n}_{name}',j,direct(z,a+l*pred)
            yield f'{n}_{name}_full',j,direct(z,a+pred)
    xx,t,_=net.encode_history(x)
    for m,j,params in grus:
        net.W.update(params)
        yield 'gru_'+m,j,direct(z,forward(xx,t).transpose(1,2,0))
def generate():
    p=adapter_bank()
    for tag in CASES_TEST:
        results=defaultdict(lambda:defaultdict(list))
        features_cache=[]
        t0=time.perf_counter()
        for b,z in enumerate(test_blocks(tag)):
            for mode,j,score in score_all(z,p):results[mode][j].append(score)
            features_cache.append({k:v for k,v in z.items() if k!='past'})
            if (b+1)%16==0:print('test',tag,b+1,'seconds',round(time.perf_counter()-t0,1),flush=True)
        group={mode:np.stack([v[i] for i in range(len(v))]) for mode,v in results.items()}
        for v in group.values():
            assert v.shape[1:]==(NT//BLOCK,4)
            assert np.isfinite(v).all()
        np.savez_compressed(ROOT/f'adapter_{tag}.npz',**group)
        np.savez(ROOT/f'cache_{tag}.npz',**join(features_cache))
def compare(x,y,same=True):
    # Samples are independent across replicates. The same test blocks are always paired.
    # Unpaired learner families use an independent-training variance sum.
    a=x.mean(-1);b=y.mean(-1)
    t=a.mean()-b.mean()
    paired=same and len(a)==len(b)
    def ss(w):
        return w.mean(1).var(ddof=1)/len(w) if len(w)>1 else 0.
    va=ss(a-b) if paired else ss(a)+ss(b)
    vb=(a.mean(0)-b.mean(0)).var(ddof=1)/a.shape[1]
    df=min([a.shape[1]-1]+[j-1 for j in (len(a),len(b)) if j>1])
    w=student.ppf(.975,df)*np.sqrt(va+vb)
    return dict(diff=t,lo=t-w,hi=t+w,train_se=np.sqrt(va),test_se=np.sqrt(vb),paired_train=int(paired),
             wins=int(((a-b).mean(1)<0).sum()) if paired or len(b)==1 else '')
def describe():
    scores=[];diff=[]
    for tag in CASES_TEST:
        with np.load(ROOT/f'adapter_{tag}.npz') as f:s={k:f[k] for k in f.files}
        for name,x in s.items():
            scores.append(dict(case=tag,method=name,models=len(x),mse=x.mean(),sd=x.mean((1,2)).std(ddof=1) if len(x)>1 else 0.,
                         **{'lag'+str(h):x[:,:,t].mean() for t,h in enumerate(GRID)}))
            for ref,y in s.items():
                if name==ref:continue
                diff.append(dict(case=tag,method=name,ref=ref,rel=x.mean()/y.mean()-1,
                      **compare(x,y,name.split('_')[0]==ref.split('_')[0])))
    save('adapter_scores',scores);save('adapter_changes',diff)
    for r in scores:
        if '_full' not in r['method']: print(r['case'],r['method'],round(r['mse'],6))
if __name__=='__main__':
    if '--table' not in sys.argv:generate()
    describe()
