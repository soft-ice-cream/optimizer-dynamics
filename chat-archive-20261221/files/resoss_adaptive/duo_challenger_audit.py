"""Independent dense log-Jacobian check of both physical supervision labels.

No compressed Kalman update, path derivative or simulator derivative routine
is used for the dense reference. Even in these small checks, the ambient
thermal plus sensor Jacobian has size 68 K by 68 K.
"""
from common import *
from posterior_gate import AMP
def force(x,m):
    v=np.sign(x)*np.maximum(0.,np.abs(x)-4.)
    z=x-v+v*(1.+v**4)**(-.25)
    g=(1.+v**4)**(-1.25)
    return np.stack([m*z[...,0]**(m-1)*z[...,1],z[...,0]**m],axis=-1)*g
def parameters(d,m,tau):
    q,p,F,G,dw,v,sg,e,c,r=d
    K=e.shape[0];S=e.shape[-1];T=K*S;h=tau/T
    ang=2*np.pi*np.array([1.,float(m)])/S+dw*h
    a=np.exp(-2*h*G);b=np.sqrt(F*(1.-a*a))
    f=np.tile((-h*a/b)[None,:],(T,1))
    f[0]*=.5
    return dict(x=q-1j*p,a=a,b=b,f=f,e=e.transpose(0,2,1).reshape(T,2),
        c=c.transpose(0,2,1).reshape(T,2),eta=r.ravel(),sg=np.tile(np.repeat(sg,2),K),
        omega=ang,scale=np.sqrt(h)*v,K=K,S=S,T=T,m=m)
def observed(x,cfg):
    j=np.arange(cfg['S'])
    mat=np.exp(-2j*np.pi*j[:,None]*np.array([1.,cfg['m']])/cfg['S'])
    mat*=2.*np.sqrt(2.)/cfg['S']
    mat[1::2]=0.
    y=np.einsum('kij...,ij->kj...',x.reshape(cfg['K'],cfg['S'],2,*x.shape[2:]),mat)
    return np.stack([y.real,y.imag],axis=2).reshape(4*cfg['K'],*x.shape[2:])
def simulate(cfg,t):
    state=cfg['x'].copy()
    rot=np.exp(1j*(cfg['omega']+cfg['scale']*cfg['c']))
    q=np.zeros((cfg['T'],2))
    for j in range(len(q)):
        q[j]=state.real
        u=cfg['e'][j]+t*cfg['f'][j]*force(q[j],cfg['m'])
        state=(state.real+1j*(cfg['a']*state.imag-cfg['b']*u))*rot[j]
    d=cfg['f']*force(q,cfg['m'])
    Y=observed(q,cfg)+cfg['sg']*cfg['eta']
    U=np.r_[(cfg['e']+t*d).ravel(),cfg['eta']]
    return Y,U,d
def chart(cfg,c):
    T=cfg['T'];N=2*T+4*cfg['K']
    # Each column is a complete independent null trajectory. Column zero
    # starts from the actual initial condition. Other columns are unit shifts.
    state=np.zeros((2,N+1),dtype=np.complex128)
    state[:,0]=cfg['x']
    rot=np.exp(1j*(cfg['omega']+cfg['scale']*c))
    q=np.zeros((T,2,N+1))
    for j in range(T):
        q[j]=state.real
        p=cfg['a'][:,None]*state.imag
        p[0,1+2*j]-=cfg['b'][0]
        p[1,2+2*j]-=cfg['b'][1]
        state=(state.real+1j*p)*rot[j,:,None]
    Q=q.reshape(-1,N+1)
    Y=observed(q,cfg)
    Y[:,1+2*T:]+=np.diag(cfg['sg'])
    M=Y[:,1:]
    G=np.linalg.solve(M@M.T,M).T
    P=np.eye(N)-G@M
    return Q[:,0],Q[:,1:],Y[:,0],M,G,P
def test_one(cfg,t,L,v):
    Y,U,d=simulate(cfg,t)
    q0,Q,R,M,G,P=chart(cfg,cfg['c'])
    mu=G@(Y-R)
    q=(q0+Q@U).reshape(-1,2)
    forward=max(abs(R+M@U-Y).max(),abs(cfg['f']*force(q,cfg['m'])-d).max())
    T=cfg['T'];N=len(U)
    assert forward<1.e-10
    # Compute dJ/dq from independent fourth-order scalar stencils.
    jac=np.zeros((2*T,N))
    for j in range(2):
        h=1.e-4
        evalq=lambda a:cfg['f']*force(q+np.eye(2)[j]*a,cfg['m'])
        delta=(-evalq(2*h)+8*evalq(h)-8*evalq(-h)+evalq(-2*h))/(12*h)
        jac[::2]+=delta[:,0,None]*Q[j::2]
        jac[1::2]+=delta[:,1,None]*Q[j::2]
    shared=np.all(cfg['c'][:,0]==cfg['c'][:,1])
    use=slice(0,1)if shared else slice(None)
    out=[]
    for l in range(2):
        E=np.zeros(N);J=np.zeros((N,N))
        E[l:2*T:2]=d[:,l];J[l:2*T:2]=jac[l::2]
        speed=np.repeat(v[:,:,l],cfg['S'],axis=0)
        if shared:assert np.all(speed[:,0]==speed[:,1])
        for clock in (False,True):
            def weight(h):
                c=cfg['c']-(h*speed if clock else 0.)
                a,A,b,B,g,p=chart(cfg,c)
                z=g@(Y-b)+p@(U-mu+h*E)
                # Full original-to-transformed Jacobian, c'=c-hv. The
                # observed feature Y changes with U, giving g M in the derivative.
                determinant=np.linalg.slogdet(g@M+p@(P+h*J))
                assert determinant[0]>0. and abs(B@z+b-Y).max()<1.e-8
                x=(a+A@z).reshape(-1,2)
                delta=z.copy()
                delta[:2*T]-=((t+h*np.eye(2)[l])*cfg['f']*force(x,cfg['m'])).ravel()
                return determinant[1]-.5*(delta@delta+np.sum(c[:,use]**2))
            h=1.e-4
            ref=(-weight(2*h)+8*weight(h)-8*weight(-h)+weight(-2*h))/(12*h)
            orig=L['fc'if clock else 'heat'][l]
            out.append(dict(index=l,clock=clock,value=orig,reference=ref,
                     error=abs(ref-orig)/(1.+abs(ref)),forward=forward))
    return out
def run():
    import duo_physics as ph
    rows=[]
    for m in (1,2,3):
        for shared in (False,True):
            for K in (1,3):
                n=3
                s=2030000000+m*1000+int(shared)*100+K
                d=ph.draws(n,K,m,s,clock='shared'if shared else'independent')
                d[0][2,:]=[4.45,4.04];d[1][2,:]=[-.4,.5]
                t=np.array([[.6,-.58],[.52,0.],[.04,.12]])
                tau=.13 if K==1 else .24
                y,L=ph.labels(d,m,t,tau)
                v=ph.velocity(d,m,y,tau)
                for i in range(n):
                    cfg=parameters([a[i]for a in d],m,tau)
                    r=test_one(cfg,t[i],{k:z[i]for k,z in L.items()},v[i])
                    rows.extend(dict(m=m,K=K,shared=shared,row=i,**k)for k in r)
                print(m,shared,K,max(r['error']for r in rows),flush=True)
    assert max(v['error']for v in rows)<1.e-6
    save('duo_challenger_audit',rows)
if __name__=='__main__':run()
