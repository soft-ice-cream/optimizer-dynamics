"""Same distribution in 129 independent uniforms, with randomized Sobol or iid sampling.
The leading coordinates explicitly include the slow phase. This is an additional strong baseline.
"""
from orientation import *
from scipy.special import ndtri
from scipy.stats import qmc
DIM=129
def uniforms(n,seed,scheme):
    if scheme=='iid':return np.random.default_rng(seed).random((n,DIM))
    if scheme=='sobol':
        assert n==2**int(np.log2(n))
        return qmc.Sobol(DIM,scramble=True,seed=seed,bits=32).random_base2(int(np.log2(n)))
    if scheme=='latin':return qmc.LatinHypercube(DIM,seed=seed).random(n)
    raise ValueError(scheme)
def draw(u,eps,lam,local=True):
    n=len(u)
    assert u.shape==(n,DIM)
    psi,phi=(2*np.pi*u[:,:2]).T
    theta=np.column_stack([phi,2*phi+psi])
    r=np.exp(1j*theta)
    I=.45+1.4*u[:,2:4]
    z=r*np.sqrt(2*I)
    p=dict(shared=(u[:,4]<.5),delta=1.3*(2*u[:,5]-1),clock=.5+1.25*u[:,6],
        kappa=lam*(.28+.68*u[:,7])*np.where(u[:,8]<.5,-1.,1.),nonlinear=np.ones(n,bool),
        force=.18+.57*u[:,9:11],gamma=.055+.165*u[:,11:13],sigma=.018+.142*u[:,13:15],
        q=z.real.copy(),p=-z.imag.copy())
    v=ndtri(np.clip(u[:,15:],2.**-48,1.-2.**-48))
    a,b=levels.iso(p,eps)
    e=v[:,:66].reshape(n,11,6).transpose(1,0,2).copy()
    e[:,p['shared'],5]=e[:,p['shared'],4]
    w,rot=a*(e[:,:,:2]+1j*e[:,:,2:4]),np.exp(1j*b*e[:,:,4:])
    obs=v[:,66:].reshape(n,12,4)
    noise=(obs[:,:,:2]+1j*obs[:,:,2:])*p['sigma'][:,None,:]
    if local:
        # Change of coordinates: independent isotropic innovations in the initial phase frames.
        w*=r
        noise*=r[:,None]
    return p,w,rot,noise
def simulate(U,eps,lam,rule='raw',L=1,local=True):
    p,w,rot,obs=draw(U,eps,lam,local)
    if rule=='raw':
        assert L==1
        return (low_path(p,w,rot,eps,'avg')+obs)[:,None]
    z=p['q']-1j*p['p']
    y=[]
    for j in range(L):
        r=np.array([1.,np.exp(2j*np.pi*j/L)])
        v=z*r
        p['q']=v.real;p['p']=-v.imag
        if rule=='full':
            t=low_path(p,w*r,rot,eps,'avg')+obs*r
        elif rule=='initial':
            t=low_path(p,w,rot,eps,'avg')+obs
        elif rule=='initial_sensor':
            t=low_path(p,w,rot,eps,'avg')+obs*r
        elif rule=='rotate_output':
            t=y[0]*r if j else low_path(p,w,rot,eps,'avg')+obs
        else:raise KeyError(rule)
        y.append(t)
    return np.stack(y,1)
def check():
    u=uniforms(1024,718000000,'iid')
    z=simulate(u,.06,1.,'full',4)
    errs=[]
    for j,t in enumerate(z.transpose(1,0,2,3)):
        v=u.copy()
        v[:,0]=(u[:,0]+j/4.)%1.
        errs.append(abs(t-simulate(v,.06,1.)[:,0]).max())
    u2=u.copy()
    u2[:,1]=(u[:,1]+.121)%1.
    y=simulate(u2,.06,1.)
    h,f=encode(y,kind='slim')
    a,b=encode(z[:,[0]],kind='slim')
    errs+=[abs(h-a).max(),abs(f-b).max()]
    p,w,r,obs=draw(u,.06,1.)
    r0=np.einsum('ntj->j',obs.real**2)/(len(u)*12)
    records=dict(change_of_variable=max(errs),noise_var=r0,
                 mean_action=np.mean(.5*(p['p']**2+p['q']**2)),shared=p['shared'].mean())
    assert max(errs)<1.e-10 and abs(records['mean_action']-1.15)<.05
    record('sobol_check',records);print(records)
if __name__=='__main__':check()
