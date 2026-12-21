"""Recompute unnormalized derivatives directly, independent of design() and gradients()."""
from sobol_test import *
def direct(X,w,scale,c):
    H,F=encode(X,kind='slim')
    x=((F-scale[0])/scale[1]).reshape(-1,F.shape[-1])
    # Physical outputs are c times the raw two-channel network. Loss = .5|h c f|^2
    # + .5 delta c^2 |f|^2 - Re(h c f).
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    f=b@w[4]+w[5]
    h=H.reshape(-1)
    err=(h*c*(f[:,0]+1j*f[:,1])-1.)
    e=c*h.conj()*err
    v=(np.column_stack([e.real,e.imag])+.02*c*c*f)/len(f)
    u=(v@w[4].T)*(1.-b*b)
    t=(u@w[2].T)*(1.-a*a)
    return np.concatenate([q.ravel() for q in (x.T@t,t.sum(0),a.T@u,u.sum(0),b.T@v,v.sum(0))])
def audit():
    scale=normalizer(719005000,.06,'slim')
    w=sc.init(len(scale[0]),32,2,np.random.default_rng(719005100))
    rows=[]
    ref=table('sobol_gradients')
    for i in (1,5):
        lam=LAM[i];c=.3*lam**2
        for key in ['iid','cycle']:
            data=[];dist=[]
            scheme,rule,L,local=RULES[key]
            for j in range(REPS):
                s=720000000+100000*j
                u=uniforms(4096//L,s+100,scheme)
                a=simulate(u,.06,lam,rule,L,local)
                y=direct(a,w,scale,c)
                with np.load(ROOT/'samplers'/f'rep_{j:02d}.npz',allow_pickle=False) as obj:
                    z=obj['G'][i,list(obj['gradient_keys']).index(key)]
                dist.append(np.linalg.norm(y-c*c*z)/np.linalg.norm(y));data.append(y)
            V=np.array(data).var(0,ddof=1).sum()
            target=next(float(r['physical']) for r in ref if r['key']==key and float(r['lam'])==lam)
            delta=abs(V-target)/V
            assert max(dist+[delta])<1.e-9
            rows.append(dict(key=key,lam=lam,max_relative_gradient=max(dist),direct=V,reported=target,relative_variance=delta))
    save('gradient_scale_check',rows)
    print(max(d['max_relative_gradient'] for d in rows),max(d['relative_variance'] for d in rows))
if __name__=='__main__':audit()
