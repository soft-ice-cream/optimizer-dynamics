"""Finite phase averaging in a minibatch. Check the moment requirements independently."""
from orientation import *
def identity():
    e=[]
    z=paths(64,105000000,.06,1.,'anti')
    y=paths(64,105000000,.06,1.,'orbit2')
    e.append(abs(z-y*np.array([[[[1.,1.]],[[1.,-1.]]]])).max())
    rng=np.random.default_rng(105000012)
    for k in (2,3,4,5,6,8):
        x=paths(32,105000004,.06,0.,'orbit'+str(k))
        h,f=encode(x)
        H=h[:,[0]]*np.exp(4j*np.pi*np.arange(k)/k)
        e.append(abs(h-H).max())
        e.append(abs(f-f[:,[0]]).max())
        v=np.exp(2j*np.pi*np.arange(k)/k)
        M=v[:,None]**np.arange(k)
        e.append(abs(M.conj().T@M/k-np.eye(k)).max())
        if k>=3:e.append(abs(np.mean(h[:,:,None]*f,axis=1)).max())
    assert max(e)<1.e-10
    print(max(e))
    record('orbit_check',dict(error=max(e),cases=6))
def explore():
    scale=normalizer(105000100,.06)
    w=sc.init(len(scale[0]),16,2,np.random.default_rng(105000101))
    rows=[]
    laws=(('raw',1),('paired',3),('difference',2),('orbit2',2),('orbit3',3),('orbit4',4),('orbit5',5),('orbit6',6),('orbit8',8))
    for lam in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
        for law,n in laws:
            vals=[];net=[]
            for j in range(4):
                a=paths(768,105010000+100*j,.06,lam,law)
                h,f=encode(a)
                x=(f-scale[0])/scale[1]
                Y=np.concatenate([np.ones((*h.shape,1)),x],axis=2)
                q=weights(law)[1]
                vals.append(np.einsum('brp,br,r->bp',Y,h.real,q))
                y=sc.forward(x.reshape(-1,x.shape[-1]),w)[1].reshape(*h.shape,-1)
                net.append(np.einsum('brp,br,r->bp',y,h.real,q))
            v=np.concatenate(vals)
            var=v.var(0,ddof=1).sum()
            paid=n*var;ann=n*np.concatenate(net).var(0,ddof=1).sum()
            if law=='raw':base=paid;annbase=ann
            rows.append(dict(lam=lam,law=law,n=n,var=var,paid=paid,ratio=paid/base,annratio=ann/annbase))
        print(lam,{x['law']:round(x['ratio'],5) for x in rows[-len(laws):]},flush=True)
    for law,n in laws:
        sub=[v for v in rows if v['law']==law][-4:]
        k=np.polyfit(np.log([v['lam'] for v in sub]),np.log([v['var'] for v in sub]),1)[0]
        goal=0 if law in ('raw','orbit2') else 2 if law in ('difference','orbit3') else 4
        assert abs(k-goal)<.15,(law,k)
        for v in rows:
            if v['law']==law:v['exponent']=k
    save('orbit_scale',rows)
if __name__=='__main__':identity();explore()
