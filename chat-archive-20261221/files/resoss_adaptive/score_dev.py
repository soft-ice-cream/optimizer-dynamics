from action_score import *
import exchange as ex
from exchange_dev import effect
def desc(X):
    v=ex.basic(X)
    h=v['slope']
    r=X.mean(1)
    c=.003+np.diff(X,axis=1).var(1)
    a=.01+np.mean(np.diff(X,axis=1)**2,1)
    w=np.column_stack([r[:,0]**2,r[:,1]])
    return dict(slope=h,rs=v['rnoise'],ws=v['wnoise'],precision=h*w/c,p2=h*w/a)
def run():
    rows=[]
    # Reuse development worlds across epsilon only for counterfactual power trends.
    for eps in (.006,.015,.03,.06,.002):
        x,y=data(65536,66000000,eps)
        m=fit(x,y,66100000)
        save_model(f'dev_score_{int(eps*1000)}',m)
        v,Y=ex.training(32768,66200000,eps)
        net=ex.train(v,Y,'flow',66300000,odd=False)
        cca=ex.train(v,Y,'cca',66300000,odd=False)
        cross=ex.train(v,Y,'cross',66300000,odd=False)
        print('eps',eps,flush=True)
        q=[]
        for on in (False,True):
            X=ex.measured(32768,66500000+on*100000,False,on,eps)
            d=desc(X)
            d.update(features(X,m))
            d.update({a:ex.predict(b,X) for a,b in [('flow',net),('cca',cca),('cross_fit',cross)]})
            q.append({k:effect(w) for k,w in d.items()})
        for k in q[0]:
            a,b=q[0][k],q[1][k]
            z=(b[0]*b[1]-a[0]*a[1])/a[1]
            rows.append(dict(eps=eps,key=k,rho0=a[0],rho1=b[0],rho_diff=z,scale=b[1]/a[1],spread=b[2]))
        print({k:round(float(v[0]),3) for k,v in q[1].items()},flush=True)
        save('score_dev',rows)
if __name__=='__main__':run()
