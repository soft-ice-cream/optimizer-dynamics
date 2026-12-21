"""Development-only checks of nonzero physical response scores."""
from period_flow import *
def probe(y,m):
    x,b=y.transpose(2,0,1)
    a=b*x.conj()**m
    b1=b[:,-1]*x[:,0].conj()**m
    b2=b[:,0]*x[:,-1].conj()**m
    p=np.column_stack([a.mean(1).real,a.mean(1).imag,a[:,-1].imag,b1.imag,b2.imag,
                       abs(x[:,-1])**2,abs(b[:,-1])**2,b1.imag**2])
    return np.tanh(.4*p)
def trial(m,seed,n=8192,K=12):
    vals=[]
    for j in range(n//256):
        d=draws(256,K,m,seed+j)
        t=np.tile(np.array([0.,.2,.5,.8]),64)
        t=t*np.random.default_rng(seed+200+j).choice([-1.,1.],size=256)
        y,a=labels(d,m,t)
        h=.0001
        diff=(probe(physical(d,m,theta=t+h)[0],m)-probe(physical(d,m,theta=t-h)[0],m))/(2*h)
        vals.append(dict(t=t,features=probe(y,m),diff=diff,shared=mask(d),**a))
    x={k:np.concatenate([z[k]for z in vals])for k in vals[0]}
    return x
def dev():
    stat=[];tests=[]
    for m in range(1,4):
        seed=1602000000+m*10000
        x=trial(m,seed,16384)
        for t in (0.,.2,.5,.8):
            keep=abs(x['t'])==t
            p=x['features'][keep]
            d=x['diff'][keep]
            f=np.column_stack([np.ones(len(p)),p])
            target=np.column_stack([np.zeros(len(p)),d])
            vals={}
            for k in ('path','heat','clock','flow','frozen','miss'):
                y=x[k][keep]
                resid=y[:,None]*f-target
                err=resid.mean(0)
                h=resid.std(axis=0,ddof=1)/np.sqrt(len(y))
                std=np.max(abs(err)/np.maximum(h,1.e-12))
                v=np.mean(y**2)
                stat.append(dict(m=m,seed=seed,t=t,key=k,n=len(y),mean=y.mean(),sd=y.std(),moment=v,
                    ratio=v/np.mean(x['path'][keep]**2),peak=abs(y).max(),worst_z=std))
                tests.extend(dict(m=m,t=t,key=k,i=j,target=target[:,j].mean(),diff=err[j],se=h[j])
                             for j in range(f.shape[1]))
                vals[k]=[round(float(v),2),round(float(std),2)]
            print(m,t,vals,flush=True)
        save('period_flow_dev',stat);save('period_flow_dev_probes',tests)
if __name__=='__main__':dev()
