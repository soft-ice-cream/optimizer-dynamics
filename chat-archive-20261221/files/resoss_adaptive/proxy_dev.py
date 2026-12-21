from proxy import *
from angles import stats,fixed
def stat(a,b):
    a=a.reshape(len(a),-1);b=b.reshape(len(b),-1)
    dot=lambda x,y:np.vdot(x,y).real
    c,d=a-a.mean(0),b-b.mean(0)
    s=float(len(a)-1)
    h,l,k=dot(c,c)/s,dot(d,d)/s,dot(c,d)/s
    return [h,l,k,dot(d.mean(0),d.mean(0)),dot(b.mean(0),b.mean(0))]
def score_x(x,m,u):
    v=residual(u,m)
    return v[:,:,1:]
def score_aux(q):
    u=project(q['posterior'])
    d=q['delta']
    b=d[:,:,1]-u[:,:,1]*d[:,:,0]
    c=d[:,:,2]-u[:,:,0]*d[:,:,0].conj()
    return np.stack([b,c],-1)
def probe():
    net.select('old')
    log=[]
    for j,(tag,m) in enumerate([('std','step'),('stress','step'),('std','band'),('std','avg')]):
        r=[];marg=[];auth=[]
        for t in range(16):
            (x,y),q=data(512,30700000+10000*j+100*t,tag,m)
            g=net.gradient((x,y),True)
            u=control_gradient(q,True)
            v=transform(x,y)
            h,_,_=real_predict(x,radial=True)
            a=score_x(x,v,h);b=score_aux(q)
            z=fixed(stats(x),'corr');w=fixed(stats(q['z']),'corr')
            zn=(z-z.mean(0))/np.maximum(z.std(0),1.e-6)
            wn=(w-w.mean(0))/np.maximum(w.std(0),1.e-6)
            v1=(a[:,:,:,None]*zn[:,None,None,:])
            v2=(b[:,:,:,None]*wn[:,None,None,:])
            r.append([stat(*args) for args in [(g,u),(a,b),(v1,v2),(v,q['delta'])]])
            marg.append(np.column_stack([b.reshape(len(x),-1),q['delta'].reshape(len(x),-1),q['w'][:,len(q['w'][0])//2:].sum(1)-q['idx']//(len(q['w'][0])//2)]))
        r=np.array(r)
        mean=np.concatenate(marg)
        test=np.column_stack([mean.real,mean.imag])
        z=np.divide(test.mean(0),test.std(0,ddof=1),out=np.zeros(test.shape[1]),where=test.std(0)>1e-12)*np.sqrt(len(test))
        for i,kind in enumerate(('gru','constant','features','moments')):
            h,l,k,_,q=r.mean(0)[i]
            log.append(dict(case=tag,method=m,score=kind,h=h,l=l,k=k,alpha=k/l,relative=(h-k*k/l)/h,unit=(h+l-2*k)/h,
                       proxy_scale_ratio=512*q/l,max_z=max(abs(z)),rms_z=np.sqrt(np.mean(z*z))))
        print(tag,m,'var ratios',np.round([q['relative'] for q in log[-4:]],3),'alpha',np.round([q['alpha'] for q in log[-4:]],3),'|z|max',round(max(abs(z)),3),flush=True)
        save('proxy_dev',log)
if __name__=='__main__':probe()
