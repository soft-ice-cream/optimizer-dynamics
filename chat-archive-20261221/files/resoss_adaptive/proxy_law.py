"""Independent calibration tests. Check the generator, not just code path agreement."""
from proxy_dev import *
from scipy.linalg import block_diag
def zmax(v):
    z=v.mean(0)/np.maximum(v.std(0,ddof=1),1e-12)*np.sqrt(len(v))
    return abs(z).max()
def checks(tag,mode,source,base,blocks=32):
    vec=[];cal=[];pcheck=[];isotropic=[];raw=[];indices=[]
    n=512;d=11
    T=2*np.eye(d)-np.eye(d,k=1)-np.eye(d,k=-1)
    mat=[]
    D=drift()[1]
    eps=CASES[tag][0]
    weights=[]
    for rho,w,Q,R,U in settings(mode,eps):
        A=np.kron(np.eye(d),Q)+np.kron(T,R)+np.kron(np.ones_like(T),U)
        B=np.eye(d)*D*eps+T*(R[0,0]/4.)
        C=np.eye(d)*D*eps+T*R[1,1]
        mat.append(np.linalg.inv(np.linalg.cholesky(block_diag(A,B,C))))
        weights.append(w)
    mat=np.stack(mat)
    for b in range(blocks):
        (x,y),q=data(n,base+b*100,tag,source,mode)
        ix=q['idx']
        z=q['innov'].reshape(n,-1)
        t=q['rad']+.1375*eps
        u=np.column_stack([z,t[:,:,0],t[:,:,1]])
        a=np.einsum('nij,nj->ni',mat[ix],u)
        vec.append(a)
        m=q['delta'].reshape(n,-1)
        pre=q['posterior'].reshape(n,-1)
        hid=np.eye(len(mat))[ix]-q['w']
        # Features measurable in the proxy, not the full simulator.
        cond=np.column_stack([np.ones(n),np.cos(z[:,0]),np.sin(z[:,1]),np.sign(t[:,0,0]),
                (q['w'][:,len(mat)//2:].sum(1)-.5),pre[:,-1].real,pre[:,-1].imag])
        cal.append((np.column_stack([m.real,m.imag])[:,:,None]*cond[:,None,:]).reshape(n,-1))
        pcheck.append(hid);indices.append(np.eye(len(mat))[ix])
    x=np.concatenate(vec);N=len(x)
    c=np.cov(x.T)
    h=np.triu_indices(len(c),k=1)
    pz=zmax(np.concatenate(pcheck))
    p=np.array(weights)
    freq=abs((np.concatenate(indices).mean(0)-p)*np.sqrt(N/(p*(1-p)))).max()
    result=dict(case=tag,mode=mode,source=source,n=N,white_mean=zmax(x),
            white_diag=abs(np.diag(c)-1).max()*np.sqrt((N-1)/2),white_offdiag=abs(c[h]).max()*np.sqrt(N-1),
            posterior_mass=pz,prior_mass=freq,conditional_moments=zmax(np.concatenate(cal)))
    assert max(list(result.values())[4:])<6.5,result
    print({k:round(float(v),3) for k,v in list(result.items())[4:]},flush=True)
    return result
def identity():
    # Gauss-Hermite quadrature of the midpoint identity for complex Gaussian measurement noise.
    x,w=np.polynomial.hermite.hermgauss(4)
    g=np.array(list(__import__('itertools').product(range(4),repeat=4)))
    weight=w[g].prod(1)/(np.pi**2)
    vals=np.sqrt(2)*x[g]
    err=[]
    u=np.random.default_rng(30994000)
    for j in range(24):
        z,b=u.normal(size=2)+1j*u.normal(size=2)
        s=u.uniform(.1,1.)
        y=z+s*(vals[:,0]+1j*vals[:,1])
        p=b+s*(vals[:,2]+1j*vals[:,3])
        v=(p*y.conj()).imag**2-.25*(abs(p)**2-abs(y)**2)**2
        target=-((b-z)**2*((b+z).conj()*.5)**2).real
        err.append(abs(weight@v-target))
    assert max(err)<1e-11
    record('midpoint_check',dict(max_error=max(err),cases=len(err)))
if __name__=='__main__':
    identity()
    rows=[]
    for j,(tag,mode,source) in enumerate([('std','coarse','step'),('stress','coarse','step'),
           ('std','coarse','band'),('std','std','band')]):
        rows.append(checks(tag,mode,source,30800000+j*10000))
        save('proxy_law',rows)
