from exchange import *
def effect(w):
    if w.ndim==2:w=w[:,None,:]
    a,b=(w-w.mean(0)).transpose(2,0,1)
    n=len(w)
    v=(a*b).sum(1)
    scale=np.sqrt(((a.T@a)*(b.T@b)).sum())/n
    rho=v.mean()/scale
    return rho,scale,v.std()/scale
def explore():
    X,Y=training(32768,50100000)
    test=[measured(16384,50200000+50000*j,j>=2,j%2==1) for j in range(4)]
    res=[]
    def row(k,ms):
        (a,_,_),(b,_,r),(c,_,_),(d,_,s)=map(effect,ms)
        res.append(dict(key=k,rho0=a,rho1=b,spread=r,stress0=c,stress1=d,spreadstress=s))
        print(k,*(round(q,4) for q in (a,b,r,c,d,s)),flush=True)
    f=[basic(x) for x in test]
    for k in f[0]:row(k,[a[k] for a in f])
    for odd in (True,False):
        w=linear_cca(X,odd)
        row(f'lin{int(odd)}',[np.einsum('ijk,jk->ik',x,w) for x in test])
    for extra,odd in [(True,True),(True,False),(False,True)]:
        for k in (['flow','one','self_clean','cross_clean','wrong','cross','cca'] if extra and odd else ['flow','cca','cross']):
            score=[[] for t in test]
            for j in range(3):
                m=train(X,Y,k,50500000+j,odd=odd,extra=extra)
                for a,x in zip(score,test):
                    pred=predict(m,x)
                    a.append(standard(pred))
                name=f'{k}{int(extra)}{int(odd)}'
                row(name+str(j),[v[-1] for v in score])
            if k!='cca':row(name+'mean',[np.mean(v,axis=0) for v in score])
    save('exchange_dev',res)
if __name__=='__main__':explore()
