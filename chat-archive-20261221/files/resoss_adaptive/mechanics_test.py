"""Check the short-time contrast against the actual 32-kick simulator, and finite history identification."""
from angles import *
from systems import params,init,noise,high,H
from bridge import F
def spectrum(p,y):
    a,b,c=F(y,p['sigma']).T
    return np.column_stack([c,a*b])
def diagnostic():
    out=[]
    for j,(tag,(eps,stress)) in enumerate(CASES.items()):
        data=[];switch=[]
        for i in range(16):
            seed=30010000+10000*j+100*i
            p=params(512,seed,stress)
            x=high(p,seed+1,eps,H,False)[0]+noise(p,seed+2,12)
            data.append(stats(x))
            switch.extend(p['shared'])
        d={k:np.concatenate([q[k] for q in data]) for k in data[0]}
        out.extend([dict(case=tag,**r) for r in diagnostics(d,dict(shared=np.array(switch)))])
    save('diagnostic',out)
def mechanics():
    B=32;n=512
    out=[]
    for group in [3,4]:
        for rate in [.65,1.05,1.65]:
            terms={eps:[] for eps in [.003,.015,.06,.12]}
            for b in range(B):
                seed=30100000+100*b
                p=params(n,seed,False,group)
                p['clock'][:]=rate
                z=init(p)
                ini=spectrum(p,z)
                for eps in terms:
                    y=high(p,seed+1,eps,1,False)[0][:,-1]
                    v=spectrum(p,y)
                    terms[eps].append((ini.conj()*v).mean(0))
            for eps,t in terms.items():
                t=np.stack(t)
                def val(w):return .5*np.log(abs(w[...,0])/abs(w[...,1]))/eps
                u=val(t.mean(0))
                target=4*rate*rate*(group==4)
                leave=val((t.sum(0)-t)/(B-1))
                out.append(dict(sector=group,s=rate,eps=eps,expected=target,measured=u,error=u-target,
                    jack_se=np.sqrt((B-1)*leave.var())))
        print('mechanics',group,flush=True)
    save('mechanics',out)
if __name__=='__main__':diagnostic();mechanics()
