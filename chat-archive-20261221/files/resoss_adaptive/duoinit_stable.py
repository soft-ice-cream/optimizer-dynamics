"""Optional compact two-gain gate with weighted QR for sharp working laws.

At mild curvature use the analytic moment equations. Extreme laws are solved
from the weighted Stein design itself to avoid squaring its condition number.
"""
from common import np,save,sys
from scipy.special import softmax
from duo_moments import powers,tables,correct,AMP
from duo_precision import order
from duo_obs import natural
import duoinit_gate as fast

def direct(s,H,M,degree,jitter,nodes):
    t,w,P,U,V=tables(nodes,degree)
    weight=softmax(np.log(w)+natural(s,H)@P[:,:5].T,axis=1)
    row=np.sqrt(weight)[...,None]
    mean=weight@P[:,:5]
    score=AMP*s[:,None,:]-AMP**2*(t@H)
    X=(P-score[:,:,0,None]*U-score[:,:,1,None]*V)*row
    target=(P[None,:,:5]-mean[:,None,:])*row
    parts=[X]
    if M is not None and M is not H:
        C=M-H
        a,v=np.linalg.eigh(.5*(C+C.swapaxes(1,2)))
        A=AMP*v*np.sqrt(np.maximum(a,0.))[:,None,:]
        for j in (0,1):
            parts.append((U*A[:,0,j,None,None]+V*A[:,1,j,None,None])*row)
    if jitter>0.:
        diag=1./np.prod(2*powers(degree)+1.,axis=1)
        reg=np.diag(np.sqrt(jitter*diag))
        parts.append(np.broadcast_to(reg,(len(s),*reg.shape)))
    Y=np.concatenate(parts,axis=1)
    norm=np.linalg.norm(Y,axis=1)
    Y/=norm[:,None,:]
    q,r=np.linalg.qr(Y,mode='reduced')
    q0=q[:,:len(P),:]
    co=np.linalg.solve(r,q0.swapaxes(1,2)@target)/norm[:,:,None]
    return co.swapaxes(1,2),mean

def gate(law,M=None,degree=4,jitter=1.e-6,scale=1.,limit=32.):
    """Set limit=0 to solve every law with QR, including mild cases."""
    s,H=law['s'],law['H']
    if degree<2 or degree>6 or jitter<0. or scale<=0. or not np.isfinite(scale):
        raise ValueError("Bad degree, jitter or scale")
    shape=np.maximum(AMP*np.max(abs(s),axis=1),AMP*AMP*np.linalg.eigvalsh(H)[:,-1])
    small=shape<limit
    if small.all():return fast.gate(law,M,degree,jitter,scale)
    B=np.empty((len(s),5,len(powers(degree))))
    T=np.empty((len(s),5))
    if small.any():
        u=dict(s=s[small],H=H[small])
        C=None if M is None or M is H else M[small]
        B[small],T[small]=fast.gate(u,C,degree,jitter,scale)
    levels=np.ceil(order(s,H)*scale).astype(int)
    for k in np.unique(levels[~small]):
        ix=np.flatnonzero((~small)&(levels==k))
        step=max(1,int(20000/(k*k)))
        for j in range(0,len(ix),step):
            sub=ix[j:j+step]
            C=None if M is None or M is H else M[sub]
            B[sub],T[sub]=direct(s[sub],H[sub],C,degree,jitter,int(k))
    if not np.isfinite(B).all() or not np.isfinite(T).all():
        raise ArithmeticError("Nonfinite compact/QR gate")
    return B,T

def run():
    g=np.random.default_rng(2430100000)
    out=[]
    for size in (1.,10.,50.,200.,500.,1000.):
        n=12
        u=g.normal(size=(n,2,2))
        H=size*u@u.swapaxes(1,2)
        H/=np.linalg.eigvalsh(H)[:,1,None,None]/size
        u=g.normal(size=(n,2,2))
        M=H+size*u@u.swapaxes(1,2)*.1
        s=size*g.uniform(-1.25,1.25,(n,2))
        L=dict(s=s,H=H)
        t=g.uniform(-.8,.8,(n,2))
        C=fast.gate(L,M)[0]
        B=gate(L,M)[0]
        G=gate(L,M,scale=1.5,limit=0.)[0]
        J=gate(L,M,scale=2.,limit=0.)[0]
        for kind in ('prior','mode'):
            if kind=='mode':t=.8*fast.gate(L,H)[1][:,:2]
            score=s-np.einsum('nij,nj->ni',H,t)
            a,b,g1,g2=[correct(t,score,v,4)for v in [C,B,G,J]]
            row=dict(size=size,kind=kind,compact=abs(a-g2).max(),adaptive=abs(b-g2).max(),
                     refined=abs(g1-g2).max(),compact_B=abs(C-J).max(),adaptive_B=abs(B-J).max(),
                     refined_B=abs(G-J).max())
            print(row,flush=True)
            out.append(row)
    save('duoinit_gate_qr',out)
if __name__=='__main__':run()
