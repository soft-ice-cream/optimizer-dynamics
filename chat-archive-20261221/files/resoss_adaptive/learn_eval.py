"""No future model selection. Direct 32-substep test observations, two crossed sampling dimensions."""
from learn import *
NT=32768
TAGS=('wall','fixed')
def crossed(diff):
    assert diff.shape[0]==TRAINREPS
    r,N=diff.shape
    v1=diff.mean(1).var(ddof=1)/r
    v2=diff.mean(0).var(ddof=1)/N
    # Conservative component sum; interaction is counted twice in expectation.
    t=student.ppf(.975,r-1)*np.sqrt(v1+v2)
    a=diff.mean()
    return a,a-t,a+t,np.sqrt(v1),np.sqrt(v2)
def forward(x,t):
    # Identical affine estimator as network.model without saving the backward tape.
    h=np.zeros((len(x),32))
    def gru(key):return net.W['encoder.'+key+'_l0']
    u=x.reshape(-1,15)@gru('weight_ih').T+gru('bias_ih')
    u=u.reshape(len(x),12,96)
    for j in range(x.shape[1]):
        v=h@gru('weight_hh').T+gru('bias_hh')
        a=u[:,j]
        r,z=np.split(net.expit(a[:,:64]+v[:,:64]),2,1)
        h=(1-z)*np.tanh(a[:,64:]+r*v[:,64:])+z*h
    y=np.concatenate((np.repeat(h[:,None],4,axis=1),t),-1)
    for k in [0,2,4]:
        q=net.W[f'head.body.{k}.weight']
        pre=y@q.T+net.W[f'head.body.{k}.bias']
        y=pre if k==4 else pre*net.expit(pre)
    y=y.reshape(len(x),4,2,2)
    y=y/np.sqrt(1.+(y*y).sum(-1,keepdims=True))
    return (y[...,0]+1j*y[...,1]).transpose(2,0,1)
def testset(stress):
    blocks=[]
    for b in range(NT//512):
        past,y=levels.sample(512,29000000+int(stress)*100000+100*b,stress,'raw',None,.06)
        x,t,q=net.encode_history(past)
        a,z,c=(y*q).transpose(2,0,1)
        if not b:
            r,w,_,_=net.model(past)
            assert np.max(abs(forward(x,t)-np.stack([r,w])))<2e-12
            assert np.max(abs(a.conj()*z-c))<1.e-12
        blocks.append((x,t,a,z))
    return blocks
def predict(blocks,wp):
    with np.load(wp) as f:net.W.update(dict(f))
    out=[]
    for x,t,a,z in blocks:
        d,g=forward(x,t)
        out.append(abs(d+a*g-z)**2)
    return np.concatenate(out)
def evaluate():
    out=[]
    for k,case in enumerate(('std','stress')):
        batch=testset(bool(k))
        loss=np.zeros((len(TAGS),len(ARMS),TRAINREPS,NT))
        start=time.perf_counter()
        for rep in range(TRAINREPS):
            for i,mode in enumerate(ARMS):
                for j,tag in enumerate(TAGS):
                    wp=LEARN/f'{rep}_{mode}_{tag}.npz'
                    err=predict(batch,wp)
                    assert err.shape==(NT,4)
                    loss[j,i,rep]=err.mean(1)
                    out.append(dict(case=case,tag=tag,rep=rep,mode=mode,mse=err.mean(),**{
                        'lag'+str(h):err[:,t].mean() for t,h in enumerate(GRID)}))
            print(case,rep,round(time.perf_counter()-start,1),flush=True)
        np.savez_compressed(LEARN/f'loss_{case}.npz',values=loss)
        save('scores',out)
def describe():
    summary=[];contrast=[];details=table('runs');scores=table('scores')
    for case in ('std','stress'):
        with np.load(LEARN/f'loss_{case}.npz') as f:l=f['values']
        for j,tag in enumerate(TAGS):
            for i,mode in enumerate(ARMS):
                rows=[r for r in details if r['tag']==tag and r['mode']==mode]
                vals=[r for r in scores if r['case']==case and r['tag']==tag and r['mode']==mode]
                u=l[j,i]
                assert len(rows)==len(vals)==TRAINREPS
                assert abs(u.mean(1)-np.array([float(r['mse']) for r in vals])).max()<1.e-12
                a,b,c,s1,s2=crossed(u-l[j,0])
                summary.append(dict(case=case,tag=tag,mode=mode,mse=u.mean(),sd=u.mean(1).std(ddof=1),
                    change=a,lo=b,hi=c,se_train=s1,se_test=s2,wins=int((u.mean(1)<l[j,0].mean(1)).sum()),
                    **{key:np.mean([float(r[key]) for r in rows]) for key in ('steps','seconds','lam','online_pilot','m')},
                    **{'lag'+str(h):np.mean([float(r['lag'+str(h)]) for r in vals]) for h in GRID}))
                for z,ref in enumerate(ARMS):
                    if z==i:continue
                    a,b,c,s1,s2=crossed(u-l[j,z])
                    contrast.append(dict(case=case,tag=tag,mode=mode,ref=ref,change=a,lo=b,hi=c,se_train=s1,se_test=s2,
                        wins=int((u.mean(1)<l[j,z].mean(1)).sum())))
    save('learning',summary);save('learning_contrasts',contrast)
    for r in summary:
        if r['tag']=='wall':print(r['case'],r['mode'],round(r['mse'],6),round(r['lo'],6),round(r['hi'],6))
if __name__=='__main__':
    if '--table' not in sys.argv:evaluate()
    describe()
