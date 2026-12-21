"""Verify observation-only deployment interfaces against independent archives."""
from graphchallenge_api import fit,np
from graphchallenge import observations,ROOT,save,load
def run():
    tr,y,t=observations(0,0,ntest=128)
    frame=load(ROOT/'graphchallenge_response_locked'/'00_0.npz')
    raw=load(ROOT/'graphchallenge_rawresponse_locked'/'00_0.npz')
    rows=[]
    for k,x,j in [('frame',frame,0),('frame_pair',frame,3),('raw',raw,0),('raw_response',raw,2),('raw_gain',raw,3)]:
        m=fit(tr.reshape(-1,*tr.shape[-2:]),method=k,seed=int(x['seed']))
        s=m.logits(y,batch=48)
        loss=np.logaddexp(0.,s*(1.-2.*t)).mean(1)
        err=abs(loss-x['loss'][:len(y),j]).max()
        p=m.predict_proba(y[:4])
        q=m.factors(y[:4])
        assert q.shape[:2]==y[:4].shape[:2] and np.isfinite(p).all()
        assert err<1.e-11,(k,err)
        rows.append(dict(method=k,gain=m.gain,beta=m.temperature,archive_error=err))
    tr,y,t=observations(0,start=1890000000,ntr=1024,ntest=128)
    avg=load(ROOT/'graphchallenge_averaging_locked'/'00_0.npz')
    for k in ('force','noise','both'):
        m=fit(tr,k)
        s=m.logits(y,batch=48)
        j=list(avg['keys']).index(k)
        loss=np.logaddexp(0.,s*(1.-2.*t)).mean(1)
        err=abs(loss-avg['loss'][:len(y),j]).max()
        assert err<1.e-11,(k,err)
        rows.append(dict(method=k,gain=m.gain,beta=m.temperature,archive_error=err))
    print('API maximum archive error',max(r['archive_error']for r in rows))
    save('graphchallenge_apicheck',rows)
if __name__=='__main__':run()
