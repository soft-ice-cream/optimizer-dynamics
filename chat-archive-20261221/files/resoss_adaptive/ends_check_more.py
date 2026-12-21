"""Additional pre-flight tests. No formal records."""
from ends_learn import *
def check():
    from ends_feedback import bundle,pair
    from period_core import draws
    import ends_layer
    rows=[]
    for h,i in enumerate((0,4,8,9,13,17)):
        s=seed(i,13,True)
        K,m,la=SETTINGS[i];b=la/np.sqrt(K)
        x=trainset(1024,K,m,la,s,large=2048,extra=True)
        tr=trainset(1024,K,m,la,s,large=2048)
        t=draws(512,K,m,s)
        for key in ('hard','rb','pair','expert','crn','origin','crn_sensorRB','pair_half','single','pair_hard',*DROP.keys()):
            v,H,L,p=vectors(x,key,1024)
            assert len(L)==(512 if key=='single'else 1024)
            if key in DROP or key=='pair':
                w=bundle(t,m,la/K,np.random.default_rng(s+1),kind='average',cap=1.,**DROP.get(key,{}))
                yy,J,T=pair(w);P=J*T
                U=ends_layer.extract(yy,m,la/K)
                assert H.min()>0. and abs(w['w']+w['wneg']-1.).max()<1.e-14
            else:U,J,P,_=vectors(tr,key,1024)
            err=max(abs(H-J).max(),abs(P-L).max(),*(abs(v[a]-U[a]).max()for a in v))
            if key!='single'and key!='origin':
                assert (abs(P)-H).max()<1.e-12
            assert err<1.e-8
            c=train(x,key,1024,b,s,**r(2.,1))
            assert np.isfinite(predict(v,c)).all()
            rows.append(dict(i=i,key=key,maxerr=err,min_weight=H.min(),max_weight=H.max()))
        assert len(vectors(x,'crn',2048)[1])==2048
        print(i,max(z['maxerr']for z in rows),flush=True)
    save('ends_check_more',rows)
    a=np.array([1.,3.,-1.,-2.,8.,0.]);b=np.array([1.,3.,-1.,8.,0.,1.])
    exact=np.mean([int(p>q)+.5*int(p==q)for i,p in enumerate(a)for j,q in enumerate(b)if i!=j])
    u=en.score(a,b,dict(sp=np.ones(6),sn=-np.ones(6)),auc=True)
    assert abs(u['auc']-exact)<1.e-14 and abs(u['check_brier']-u['brier'])<1.e-14
if __name__=='__main__':check()
