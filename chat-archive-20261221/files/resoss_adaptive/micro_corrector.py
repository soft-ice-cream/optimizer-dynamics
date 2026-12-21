"""Reconstruct fast discrepancies in displacement observations of a 1:2 averaged oscillator.
All arithmetic is on CPU. Corrections apply to the output map, never the recursion or the labels.
"""
from common import *
import sensor_avg as sa
import sensor_score as ss
import strong_linear as sl
from itertools import permutations
from functools import lru_cache

P=16
OMEGA=2*np.pi*np.array([1.,2.])/(2*P)
TWO=np.sqrt(2.)
def real(z):
    return np.stack([z.real,z.imag],axis=-1).reshape(*z.shape[:-1],4)

def bilinear(A,B):
    """Symmetric cubic representing x -> DA(x)[B(x)] for homogeneous quadratics."""
    v=2*np.einsum('ijk,klm->ijlm',A,B)
    return sum(v.transpose((0,)+q) for q in permutations((1,2,3)))/6.

@lru_cache(None)
def matrices():
    phases=np.arange(2*P+1)[:,None]*OMEGA
    displacement=np.zeros((2*P+1,2,4));force=np.zeros_like(displacement)
    for j in range(2):
        s=np.sin(phases[:,j]);c=np.cos(phases[:,j])
        displacement[:,j,2*j:2*j+2]=TWO*np.column_stack([c,-s])
        force[:,j,2*j:2*j+2]=np.column_stack([s,c])/TWO
    q1,q2=displacement.transpose(1,0,2)
    f1,f2=force.transpose(1,0,2)
    outer=lambda v,a,b: np.einsum('ri,rj,rk->rijk',v,a,b)
    U=outer(f1,q1,q2)+outer(f1,q2,q1)+outer(f2,q1,q1)
    F=.25*(U[:-1:2]+2*U[1::2]+U[2::2])
    R=F.mean(0);RR=bilinear(R,R)
    first=np.zeros_like(R);second=np.zeros_like(RR)
    path=[first];twice=[second]
    for r in range(P):
        for j,w in ((2*r,.25),(2*r+1,.5),(2*r+2,.25)):
            a=(w/P)*U[j]
            second=second+bilinear(a,first)
            first=first+a
        path.append(first);twice.append(second)
    S=np.stack(path);T=np.stack(twice)
    r=np.arange(P+1)/P
    chi=S-r[:,None,None,None]*R
    cross=np.stack([bilinear(q,R) for q in chi])
    secular=T[-1]-.5*RR
    eta=T-.5*(r*r)[:,None,None,None,None]*RR-r[:,None,None,None,None]*cross
    psi=eta-r[:,None,None,None,None]*secular
    V=displacement[::2].sum(1)
    X2=np.einsum('ri,rijk->rjk',V,chi)
    X3=np.einsum('ri,rijkl->rjkl',V,eta)
    X3d=np.einsum('ri,ijkl->rjkl',V,secular)
    # Momentum loss in the rotating frame is a projection at the left end of each fine step.
    M=2.*np.einsum('rji,rjk->rik',force,force)
    delta=M[:-1:2]+M[1::2]-np.eye(4)
    G=-np.concatenate([np.zeros_like(delta[:1]),np.cumsum(delta,axis=0)])/P
    damping=np.einsum('ri,rij->rj',V,G)
    return dict(U=U,F=F,R=R,RR=RR,S=S,T=T,chi=chi,psi=psi,eta=eta,V=V,
                secular=secular,X2=X2,X3=X3,X3d=X3d,G=G,damping=damping)

def reconstruct(z,eps,kappa,order=1,gamma=None):
    """z shape (N,T,16,2), initial value read at sample r=0, signed kappa per trajectory."""
    if order not in (0,1,2):raise ValueError(order)
    y=TWO*(z*sa.CARRIER).real.sum(-1)
    if order==0 and gamma is None:return y
    D=matrices()
    x=real(z)
    if gamma is not None:
        y+=eps*np.einsum('ntri,ri,ni->ntr',x,D['damping'][:P],np.repeat(gamma,2,axis=-1))
    if order==0:return y
    t=(eps*np.asarray(kappa))[:,None,None]
    y+=t*np.einsum('...ri,rij,...rj->...r',x,D['X2'][:P],x)
    if order==2:
        N=np.arange(z.shape[1])
        c=D['X3'][None,:P]+N[:,None,None,None,None]*D['X3d'][None,:P]
        y+=t*t*np.einsum('ntri,ntrj,ntrk,trijk->ntr',x,x,x,c)
    return y

def thermal_noise(w):
    """Recover directions of the two momentum innovations at the two fine left endpoints.
    Real and imaginary components of w are the two source Gaussian variables.
    Shape (steps,N,2); no change of total kick power in expectation.
    """
    r=np.arange(len(w))%P
    first=-1j*np.exp(-2j*r[:,None]*OMEGA)
    middle=first*np.exp(-1j*OMEGA)
    return first[:,None,:]*w.real+middle[:,None,:]*w.imag

def draw(n,seed,eps,lam,law='triple',orders=(1,),stress=False,thermal=False,damping=False):
    p=sa.params(n,seed,stress)
    k=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)*lam
    w,rot=sa.low_independent(p,seed+1,eps/P,P*12-1)
    if thermal:w=thermal_noise(w)
    obs=np.random.default_rng(seed+2).standard_normal((n,12,P))*np.sqrt(P)*p['sigma'][:,0,None,None]
    signs={'triple':(1.,-1.,0.),'pair':(1.,0.),'on':(1.,),'off':(0.,)}[law]
    out={i:[] for i in orders}
    for sign in signs:
        p['kappa']=sign*k
        p['nonlinear'][:]=sign!=0.
        z=sa.low_path(p,w,rot,eps/P,'avg').reshape(n,12,P,2)
        gamma=p['gamma'] if damping else None
        for i in orders:out[i].append(reconstruct(z,eps,p['kappa'],i if sign else 0,gamma)+obs)
    return {i:np.stack(a,1) for i,a in out.items()}

def generate_orders(seed,eps,lam,law='triple',total=6144,orders=(0,1,2),stress=False,thermal=False,damping=False):
    """Keep branch order and all underlying random streams identical to sensor_score.generate."""
    if law=='independent':
        if total%2:raise ValueError('complete groups required')
        # For training budgets above 30720 the default 3000 offset would reuse random streams.
        offset=max(3000,100*((total//2+511)//512))
        a=generate_orders(seed,eps,lam,'on',total//2,orders,stress,thermal,damping)
        b=generate_orders(seed+offset,eps,lam,'off',total//2,orders,stress,thermal,damping)
        return {i:np.concatenate([a[i],b[i]],axis=1) for i in orders}
    L={'on':1,'off':1,'pair':2,'triple':3}[law]
    if total%L:raise ValueError('complete groups required')
    n=total//L
    parts=[draw(min(512,n-j),seed+100*(j//512),eps,lam,law,orders,stress,thermal,damping)
           for j in range(0,n,512)]
    return {i:np.concatenate([a[i] for a in parts]) for i in orders}

def generate(seed,eps,lam,law='triple',total=6144,order=1,thermal=False,damping=False):
    return generate_orders(seed,eps,lam,law,total,(order,),thermal=thermal,damping=damping)[order]

def initial_rule():
    # Exact action and angular integration for polynomials through degree four.
    action=1.15+.7/np.sqrt(3.)*np.array([-1.,1.])
    angle=2.*np.pi*(np.arange(7)+.125)/7.
    a,b,c,d=[v.ravel() for v in np.meshgrid(action,action,angle,angle,indexing='ij')]
    return np.column_stack([np.sqrt(a)*np.exp(1j*c),np.sqrt(b)*np.exp(1j*d)])

def quad(A,x):
    return np.einsum('ijk,...j,...k->...i',A,x,x)

def cubic(A,x):
    return np.einsum('ijk,...i,...j,...k->...',A,x,x,x)

def deterministic():
    D=matrices()
    V=D['V'][1]
    x=real(initial_rule())
    w=x@D['V'][0]
    r=quad(D['R'],x)
    a=V@np.einsum('ijkl,nj,nk,nl->in',D['RR'],x,x,x)/2./P**2
    b=2*np.einsum('ij,ni,nj->n',D['X2'][1],x,r)/P
    c=cubic(D['X3'][1],x)
    phys=np.einsum('i,ijkl,nj,nk,nl->n',V,D['T'][1],x,x,x)
    assert abs(phys-a-b-c).max()<1.e-14
    return np.array([w@t/len(x) for t in (a,a+b,a+b+c,phys)])

def matrix(z):
    y=np.zeros((*z.shape[:-1],4,4))
    for j in (0,1):
        k=j*2
        y[...,k,k]=y[...,k+1,k+1]=z[...,j].real
        y[...,k+1,k]=z[...,j].imag
        y[...,k,k+1]=-z[...,j].imag
    return y

def transform(A,B,C,T):
    t=np.einsum('nij,jkl->nikl',A,T)
    t=np.einsum('njk,nikl->nijl',B,t)
    return np.einsum('nkl,nijl->nijk',C,t)

def expected_step(eps,p,g):
    """Exact polynomial in lambda at order two. Quadrature over damping, clocks and detuning."""
    import independent_theory as ref
    z=real(initial_rule());D=matrices()
    x,w=np.polynomial.legendre.leggauss(p)
    u,v=np.polynomial.hermite.hermgauss(g)
    four=[(x,w/2)]*4+[(u*TWO,v/np.sqrt(np.pi))]*2
    grid=np.column_stack([y.flatten() for y in np.meshgrid(*(a for a,b in four),indexing='ij')])
    weight=np.prod(np.meshgrid(*(b for a,b in four),indexing='ij'),axis=0).flatten()
    y=z@D['V'][0]
    V=np.einsum('n,na,nb,nc->abc',y,z,z,z)/len(z)
    U=y@z/len(z)
    c=D['X2'][1];b=D['X3'][1]
    dt=eps/P
    out=np.zeros(4)
    impulses=np.zeros((1,4,2),complex)
    impulses[0,:]=np.eye(4)[:,::2]+1j*np.eye(4)[:,1::2]
    kicks=real(thermal_noise(impulses)[0])
    cov=kicks.T@kicks
    for j in range(0,len(grid),1024):
        a0,b0,s0,d0,h1,h2=grid[j:j+1024].T
        theta=weight[j:j+1024]
        ga,gb=.1375+.0825*a0,.1375+.0825*b0
        s=1.125+.625*s0;delta=1.3*d0
        gamma=np.column_stack([ga,gb])
        H=matrix(np.exp(.5*dt*(-gamma+1j*np.column_stack([np.zeros(len(delta)),delta]))))
        var=np.repeat(.5*.465*(-np.expm1(-2*gamma*dt)),2,axis=1)
        aux=np.einsum('ijkl,njkl->ni',D['RR'],transform(H,H,H,V))
        for shared in (0,1):
            phase=s[:,None]*np.sqrt(dt)*np.column_stack([h1,2.*(h1 if shared else h2)])
            clock=matrix(np.exp(1j*phase))
            M=clock@H
            L=M@H
            shrink=np.exp(-2.*s*s*dt*(1.-shared))
            second=np.sum((D['V'][1]@M)*aux,1)*shrink/(2*P**2)
            rot=np.einsum('jkl,nikl->nij',D['R'],transform(L,H,H,V))
            dx=2*np.sum((c@M)*rot,axis=(1,2))*shrink/P
            base=np.einsum('ijk,nijk->n',b,transform(L,L,L,V))
            # Average the cubic over the centered thermal innovation analytically.
            cubic_term=base+3*np.einsum('ijj,ni,nj->n',b,L@U,var)
            end=matrix(np.exp(1j*(phase+dt*np.column_stack([np.zeros(len(delta)),delta]))))
            sigma=end@(cov[None,:,:]*var[:,None,:])@end.transpose(0,2,1)
            aligned=base+3*np.einsum('ijk,ni,njk->n',b,L@U,sigma)
            all_coeffs=np.column_stack([second,second+dx,second+dx+cubic_term,second+dx+aligned])
            out+=.5*theta@all_coeffs
    out*=eps**2*ref.EK2
    return np.r_[out,ref.coefficients(eps,8)[0]]

def direct_witness(eps=.06):
    """Check the moment-tensor formula against an independent signed interpolation.

    A first-step averaged state is cubic in t. Corrected displacement has degree at most eleven.
    The symmetric branch average has degree at most five in t squared, so six knots suffice.
    The heat cubature integrates the required second coefficient exactly.
    """
    import independent_theory as ref
    x0=initial_rule()
    unit=2.*np.vstack([np.eye(4),-np.eye(4)])
    heat=unit[:,::2]+1j*unit[:,1::2]
    dt=eps/P
    v=np.sqrt(.5*.465*(-np.expm1(-2*.1375*dt)))
    # Match one Legendre node for each nuisance and two Hermite nodes for each angular innovation.
    cases=np.array([(c,a,b) for c in (0,1) for a in (-1.,1.) for b in (-1.,1.)])
    idx=np.repeat(cases,len(x0)*len(heat),axis=0)
    X=np.tile(np.repeat(x0,len(heat),axis=0),(len(cases),1))
    s=v*np.tile(heat,(len(x0)*len(cases),1))[None]
    phase=1.125*np.sqrt(dt)*np.column_stack([idx[:,1],2*np.where(idx[:,0],idx[:,1],idx[:,2])])
    rot=np.exp(1j*phase)[None]
    p=dict(q=TWO*X.real,p=-TWO*X.imag,delta=np.zeros(len(X)),
           gamma=np.full(X.shape,.1375),clock=np.full(len(X),1.125),shared=idx[:,0].astype(bool))
    Y0=p['q'].sum(1)
    def evaluate(t):
        p['kappa']=np.full(len(X),t/eps)
        z=sa.low_path(p,s,rot,dt,'avg')[:,1]
        alt=z+(thermal_noise(s)[0]-s[0])*rot[0]
        D=matrices()
        def row(a):
            x=real(a)
            f=x@D['V'][1]
            g=f+t*np.einsum('ni,ij,nj->n',x,D['X2'][1],x)
            return f,g,g+t*t*cubic(D['X3'][1],x)
        return np.array([np.mean(Y0*a) for a in (*row(z),row(alt)[-1])])
    u=np.arange(6)/5.
    w=np.linalg.solve(np.vander(u*u,6,increasing=True).T,np.eye(6)[1])
    d=np.stack([.5*(evaluate(t)+evaluate(-t)) for t in u])
    estimate=(w@(d-d[0]))*eps**2*ref.EK2
    return abs(estimate-expected_step(eps,1,2)[:4]).max()

def free_paths(X,t):
    """Deterministic mechanical primitive kicks versus averaged and corrected observations."""
    n=len(X);E=12*P
    a=TWO*X.real;v=-TWO*X.imag
    z=[];l=.5*t/(2*P)
    for i in range(E*2):
        if i%2==0:z.append(a.sum(1).copy())
        levels.gen.v_kick(v,a,l)
        a,v=levels.gen.rotate(a,v,OMEGA)
        levels.gen.v_kick(v,a,l)
    q=np.stack(z,1).reshape(n,12,P)
    p=dict(q=TWO*X.real,p=-TWO*X.imag,gamma=np.zeros_like(a),delta=np.zeros(n),
           kappa=np.full(n,t),shared=np.ones(n,dtype=bool),clock=np.zeros(n))
    w=np.zeros((E-1,n,2),complex)
    path=sa.low_path(p,w,np.ones_like(w),1/P,'avg').reshape(n,12,P,2)
    return q,np.stack([reconstruct(path,1.,p['kappa'],k) for k in (0,1,2)])

def thermal_ratio(eps):
    """Thermal variance at the second sample with no coupling, detuning or stochastic clock."""
    d=eps/(2*P)
    a=np.exp(-2*.1375*d)
    # A unit kick before each of two rotations.
    s=np.sin(OMEGA);c=np.cos(OMEGA)
    actual=(np.square((1+a)*s*c)+s*s)*.465*(1-a*a)
    average=.465*(1-np.exp(-2*.1375*eps/P))
    return actual/average

def verify_thermal():
    """Impulse-response verification independent of the angular likelihood."""
    import sideband as sb
    # 64 basis innovations in a full period; each row probes one unit primitive momentum kick.
    eye=np.eye(P*4).reshape(P,4,-1).transpose(0,2,1)
    w=eye[...,::2]+1j*eye[...,1::2]
    mapped=thermal_noise(w)
    q=np.zeros((P*4,2));p=np.zeros_like(q)
    slow=[real((q-1j*p)/TWO)];raw=[]
    for r in range(P):
        raw.append(q.sum(1))
        for j in (0,1):
            p+=TWO*eye[r,:,j::2]
            q,p=levels.gen.rotate(q,p,OMEGA)
        slow.append(real((q-1j*p)*np.exp(-2j*(r+1)*OMEGA)/TWO))
    errs={}
    direct=np.diff(np.stack(slow),axis=0)
    errs['rotating_impulse']=abs(direct-real(mapped)).max()
    cov=np.einsum('rni,rnj->rij',direct,direct)
    errs['period_covariance']=abs(cov.mean(0)-np.eye(4)).max()
    errs['trace']=abs(np.trace(cov,axis1=1,axis2=2)-4).max()
    y=np.column_stack(raw)
    z=real(y@sa.BASIS)
    for width in (1,5,12):
        B=np.column_stack([slow[-1]-z,z,y@sb.basis(width)])
        ref=sb.precompute(width)[2]
        errs[f'sideband_{width}']=abs(B.T@B/P-ref).max()
    # One-sample thermal variance ratio for each mode at its leading order.
    simple=2*(np.sin(OMEGA)*np.cos(OMEGA))**2*2+np.sin(OMEGA)**2
    measured=(y[:,1].reshape(P,4)[0].reshape(2,2)**2).sum(1)/2.
    errs['thermal_variance']=abs(measured-simple).max()
    assert max(errs.values())<1.e-11
    return errs

def verify():
    import sideband as sb
    import independent_theory as ref
    X=initial_rule()[::9]
    z=real(X)
    D=matrices()
    err={}
    err.update(verify_thermal())
    err['direct_witness']=direct_witness()
    assert err['direct_witness']<1.e-14
    err['periodic']=max(abs(D['chi'][[0,-1]]).max(),abs(D['psi'][[0,-1]]).max())
    err['force']=abs(np.einsum('rijk,nj,nk->nri',D['F'],z,z)-sb.force(X[:,None])[:,0]).max()
    a,b=X.T
    exact=real(np.column_stack([1j*a.conj()*b/TWO,.5j*a*a/TWO]))
    err['average']=abs(quad(D['R'],z)-exact).max()
    q0,_=free_paths(X,0.)
    rows=[]
    for t in (.004,.002,.001,.0005):
        q,w=free_paths(X,t)
        e=np.sqrt(np.mean((w-q)**2,axis=(1,2,3)))
        rows.append(dict(t=t,raw=e[0],first=e[1],second=e[2]))
    slopes=[np.polyfit(np.log([r['t'] for r in rows]),np.log([r[k] for r in rows]),1)[0]
            for k in ('raw','first','second')]
    save('micro_scaling',rows)
    assert np.max(abs(np.array(slopes)-np.arange(1.,4.)))<.04
    def residual(t):
        q,u=free_paths(X,t);r,v=free_paths(X,-t)
        # The linear and quadratic coefficients must agree for all 192 samples.
        return np.array([((q-r)-(u[1]-v[1]))/(2*t),((q-u[2])+(r-v[2]))/(2*t*t)])
    a=(4*residual(.00025)-residual(.0005))/3.
    err['first_full']=abs(a[0]).max();err['second_full']=abs(a[1]).max()
    for law in ('independent','pair','triple'):
        base=ss.generate(920000000,.06,.5,law,total=192)
        b=generate_orders(920000000,.06,.5,law,total=192)
        err[law]=max(abs(base-b[0]).max(),*[abs(base[:,-1]-v[:,-1]).max() for v in b.values()])
    all0=generate_orders(920002000,.06,0.,total=192)
    err['zero']=max(abs(x-x[:,0:1]).max() for x in all0.values())
    assert max(err.values())<5.e-6
    data=[]
    for eps in (.06,.015):
        low=expected_step(eps,3,4)
        high=expected_step(eps,5,7)
        phys,orig=ref.coefficients(eps,8)
        assert abs(high[0]-orig)<1.e-17
        assert abs(high[4]-phys)<1.e-18
        data.append(dict(eps=eps,average=high[0],first=high[1],second=high[2],second_heat=high[3],physical=high[4],
                         first_rel=high[1]/high[4]-1,second_rel=high[2]/high[4]-1,heat_rel=high[3]/high[4]-1,
                         quadrature=abs(high-low).max(),heat_1=thermal_ratio(eps)[0],
                         heat_2=thermal_ratio(eps)[1]))
    save('micro_witness',data)
    check=dict(errors=err,slopes=slopes,deterministic=deterministic().tolist())
    record('micro_check',check)
    print(check,data,flush=True)

REPETITIONS=6
GROUPS=512
BATCH=4096
RANK=25
TRAIN=(('moments',.1,'fisher'),('tangent',.8,'offset'),('side',.1,'fisher'),('hybrid',.1,'fisher'))
SPECS=('raw','first','second','heat','first_heat','second_heat')

def features(raw,eps,lam):
    import sideband as sb
    D=matrices()
    y=raw.reshape(-1,12,P)
    f=sl.extract(y,eps,lam)
    h=real(y@sa.BASIS)
    v=sb.basis(5)
    # S_r at the start of the nominal fast period, evaluated on a measured proxy.
    u=(np.einsum('nti,rij,ntj->ntr',h,D['X2'][:P],h))@v
    g=quad(D['R'],h)
    b=((g@D['V'][:P].T)*(np.arange(P)/P))@v
    d=y@v
    scale=1./np.maximum((d*d).mean((1,2)),.005)
    b*=eps*lam*sl.STRENGTH
    u*=eps*lam*sl.STRENGTH
    def dot(a,c):return scale*(a*c).sum((1,2))
    a=dot(b,d);c=dot(u,d)
    y0,_,y1,_,y2,_,h=f['compact'][:,:7].T
    p=sl.expit(h)
    work=y0+(1.-p)*y1+p*y2
    f['side']=np.column_stack([a*a-dot(b,b),c*c-dot(u,u),a*c-dot(b,u),work*a,work*c])
    f['hybrid']=np.column_stack([f['side'],f['fixed']])
    return {key:f[key] for key in ('moments','tangent','fixed','llr','side','hybrid')}

def physical_reference(i):
    case,eps,lam,n=sl.CASES_SL[i]
    X=[]
    for b in range(4):
        seed=924000000+1000000*i+1000*b
        triple=[sl.physics(BATCH,seed,eps,lam*sign,bool(sign)) for sign in (1.,-1.,0.)]
        X.append(np.stack([features(z,eps,lam)['side'] for z in triple],1))
    Z=np.concatenate(X)
    assert Z.shape==(16384,3,5)
    v=.5*(Z[:,0]+Z[:,1])-Z[:,2]
    return dict(mean=v.mean(0),sd=Z[:,2].std(0),se=v.std(0,ddof=1)/np.sqrt(len(v)))

def train_case(i):
    case,eps,lam,n=sl.CASES_SL[i]
    models={};responses={}
    for j in range(REPETITIONS):
        seed=921000000+1000000*i+30000*j
        for thermal in (False,True):
            block=generate_orders(seed,eps,lam,thermal=thermal)
            assert all(b.shape==(2048,3,12,P) for b in block.values())
            for order in range(3):
                y=block[order]
                tag=SPECS[order+3*int(thermal)]
                z=features(y,eps,lam)
                d=z['side'].reshape(-1,3,5)
                responses[f'{tag}__{j}']=(.5*(d[:,0]+d[:,1])-d[:,2]).mean(0)
                for key,rho,method in TRAIN:
                    models[f'{key}__{tag}__{j}']=sl.single_model(z,'triple',key,rho,method)
        print('trained',case,j,flush=True)
    sl.save_models(ROOT/f'micro_{case}_models.npz',models)
    return models,responses

def evaluate(i):
    from scipy.stats import rankdata
    case,eps,lam,n=sl.CASES_SL[i]
    start=time.perf_counter()
    models,responses=train_case(i)
    ref=physical_reference(i)
    np.savez_compressed(ROOT/f'micro_{case}_response.npz',**responses,**ref)
    keys=['fixed','llr']+list(models)
    by_kind={}
    for key,rho,method in TRAIN:
        ids=[j for j,t in enumerate(keys) if t in models and models[t][0]==key]
        f=[models[keys[j]] for j in ids]
        by_kind[key]=(ids,np.column_stack([m[1] for m in f]),np.array([m[2] for m in f]),
                      np.array([float(m[3]) for m in f]))
    scores=[];aucs=[]
    for b in range(GROUPS*n//BATCH):
        D=[]
        for split in range(3):
            seed=927000000+1000000*i+100000*split+1000*b
            raw=sl.physics(BATCH,seed,eps,lam,split==2)
            z=features(raw,eps,lam)
            y=np.empty((BATCH,len(keys)))
            y[:,:2]=np.column_stack([z['fixed'],z['llr']])
            for key,(ids,coef,intercept,add) in by_kind.items():
                y[:,ids]=z[key]@coef+intercept+z['fixed'][:,None]*add
            if b==0 and split==0:
                for key,m in models.items():
                    assert abs(y[:,keys.index(key)]-sl.apply(z,m)).max()<1.e-8
            assert np.isfinite(y).all()
            D.append(y)
        scores.append(np.stack([a.reshape(-1,n,len(keys)).sum(1) for a in D]))
        rank=rankdata(np.vstack(D[1:]),axis=0,method='average')
        aucs.append((rank[BATCH:].mean(0)-.5*(BATCH+1))/BATCH)
        if b%8==0:print('evaluate',case,b,round(time.perf_counter()-start,2),flush=True)
    S=np.concatenate(scores,axis=1)
    assert S.shape==(3,GROUPS,len(keys))
    np.savez_compressed(ROOT/f'micro_{case}_holdout.npz',keys=keys,group=S,auc=aucs)
    print('done',case,round(time.perf_counter()-start,2),flush=True)

def summary():
    from scipy.stats import ttest_1samp
    results=[];avgs=[];diff=[];responses=[]
    for case,eps,lam,n in sl.CASES_SL:
        with np.load(ROOT/f'micro_{case}_holdout.npz',allow_pickle=False) as f:
            keys=list(f['keys'])
            ref,neg,pos=f['group']
            auc=f['auc'].mean(0)
        threshold=np.sort(ref,axis=0)[-RANK]
        roc=np.sort(neg,axis=0)[-RANK-1]
        assert np.all((neg>roc).sum(0)==RANK)
        assert RANK==int(.05*(GROUPS+1))
        fp=(neg>threshold).mean(0)
        power=(pos>threshold).mean(0)
        aligned=(pos>roc).mean(0)
        for j,key in enumerate(keys):
            results.append(dict(case=case,n=n,groups=GROUPS,key=key,k=RANK,threshold=threshold[j],
                                false_positive=fp[j],power=power[j],empirical_roc=aligned[j],auc=auc[j]))
        for kind,_,_ in TRAIN:
            bank={}
            for tag in SPECS:
                ids=[keys.index(f'{kind}__{tag}__{j}') for j in range(REPETITIONS)]
                bank[tag]=power[ids]
                p,l,h=ci(power[ids])
                avgs.append(dict(case=case,n=n,method=kind,simulator=tag,mean=p,low=l,high=h,
                                 false_positive=fp[ids].mean(),empirical_roc=aligned[ids].mean(),auc=auc[ids].mean()))
            if kind in ('side','hybrid'):
                for ref_key in ('raw','heat','first_heat'):
                    d=bank['second_heat']-bank[ref_key]
                    q,l,h=ci(d)
                    v=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(q)<1.e-14)
                    diff.append(dict(case=case,method=kind,simulator='second_heat',other=ref_key,
                                     delta=q,low=l,high=h,wins=(d>0).sum(),p=v,primary=1,holm=''))
        with np.load(ROOT/f'micro_{case}_response.npz',allow_pickle=False) as f:
            center=f['mean']/f['sd']
            for tag in ('reference',*SPECS):
                Z=(np.stack([f[f'{tag}__{j}'] for j in range(REPETITIONS)])/f['sd']
                   if tag!='reference' else center[None])
                error=np.sqrt(np.mean((Z-center)**2,1))
                avg=Z.mean(0)
                se=f['se']/f['sd'] if tag=='reference' else Z.std(0,ddof=1)/np.sqrt(len(Z))
                responses.append(dict(case=case,simulator=tag,rmse=error.mean(),mean_rmse=np.sqrt(np.mean((avg-center)**2)),
                                      **{f'v{i+1}':v for i,v in enumerate(avg)},**{f'se{i+1}':v for i,v in enumerate(se)}))
    assert sl.ps.adjust(diff)==18
    save('micro_results',results);save('micro_averages',avgs)
    save('micro_differences',diff);save('micro_response',responses)
    print('rows',len(results),len(avgs),flush=True)
    for r in diff:
        if r['other']=='raw':print(r['case'],r['method'],r['delta'],r['holm'])

def null_mean(eps,order):
    """Analytic clock average for E[Y0 Y1] under the null. Integrate the parameter priors."""
    x,w=np.polynomial.legendre.leggauss(order)
    a,b,c=np.meshgrid(x,x,x,indexing='ij')
    weights=np.prod(np.meshgrid(w/2,w/2,w/2,indexing='ij'),axis=0)
    g=.1375+.0825*a
    speed=1.125+.625*b
    h=eps/P
    decay=np.exp(-g*h)
    vals=np.zeros(3)
    for j in range(2):
        delta=j*1.3*c
        angle=OMEGA[j]+.5*h*delta
        attenuation=1.15*np.exp(-.5*(j+1)**2*speed*speed*h)
        p=np.cos(angle)**2-decay*np.sin(angle)**2
        m=decay*np.cos(2*angle)
        a0,b0=matrices()['damping'][1,2*j:2*j+2]
        q=m+eps*g*decay*(a0*np.cos(h*delta)+b0*np.sin(h*delta))/TWO
        vals+=np.sum(np.stack([p,m,q])*(weights*attenuation),axis=(1,2,3))
    return vals

def null_paths(X,eps,gamma):
    """Zero interaction, heat and clock. Check the anisotropic damping corrector over 192 samples."""
    n=len(X)
    q=TWO*X.real;p=-TWO*X.imag
    dt=eps/(2*P)
    a=np.exp(-2*gamma*dt)
    path=[]
    for i in range(24*P):
        if i%2==0:path.append(q.sum(1).copy())
        q,p=levels.gen.rotate(q,a*p,OMEGA)
    x=np.stack(path,1).reshape(n,12,P)
    slow=X[:,None,:]*np.exp(-gamma[:,None,:]*(eps/P*np.arange(12*P))[None,:,None])
    slow=slow.reshape(n,12,P,2)
    b=reconstruct(slow,eps,np.zeros(n),0)
    c=reconstruct(slow,eps,np.zeros(n),0,gamma)
    return np.sqrt(np.mean((b-x)**2)),np.sqrt(np.mean((c-x)**2))

def null_checks():
    checks={'damping_periodic':abs(matrices()['G'][[0,-1]]).max()}
    X=initial_rule()[::9]
    gamma=np.random.default_rng(920003000).uniform(.055,.22,(len(X),2))
    rows=[]
    for eps in (.06,.03,.015,.0075,.00375):
        p,a,b=null_mean(eps,8)
        d=abs(null_mean(eps,5)-np.array([p,a,b])).max()
        v,w=null_paths(X,eps,gamma)
        rows.append(dict(eps=eps,physical=p,average=a,damped=b,raw_gap=p-a,corrected_gap=p-b,
                         quadrature=d,raw_rmse=v,corrected_rmse=w))
    t=np.log([r['eps'] for r in rows[-3:]])
    for k,m in [('raw_gap',1),('corrected_gap',2),('raw_rmse',1),('corrected_rmse',2)]:
        y=np.log([abs(r[k]) for r in rows[-3:]])
        checks[k+'_rate']=np.polyfit(t,y,1)[0]
        assert abs(checks[k+'_rate']-m)<.05
    checks['stream_match']=0.
    for law in ('independent','pair','triple'):
        a=generate(920005000,.06,.5,law,192,order=0,thermal=True,damping=True)
        b=generate(920005000,.06,.5,law,192,order=2,thermal=True,damping=True)
        checks['stream_match']=max(checks['stream_match'],abs(a[:,-1]-b[:,-1]).max())
    assert checks['stream_match']==0. and checks['damping_periodic']<1.e-14
    save('micro_null',rows)
    record('micro_null_check',checks)
    print(checks,rows[0],flush=True)

def audit():
    from scipy.stats import t as td
    results=table('micro_results')
    avgs=table('micro_averages')
    diffs=table('micro_differences')
    shifts=table('micro_response')
    err=0.;seeds=set()
    for i,(case,eps,lam,n) in enumerate(sl.CASES_SL):
        with np.load(ROOT/f'micro_{case}_holdout.npz',allow_pickle=False) as f:
            keys=list(f['keys'])
            cal,u,v=f['group']
            auc=f['auc']
        assert len(keys)==len(set(keys))==146
        assert len(cal)==len(u)==len(v)==GROUPS
        assert np.isfinite([cal,u,v]).all() and (auc>=0.).all() and (auc<=1.).all()
        decision={}
        for j,key in enumerate(keys):
            r,=[r for r in results if r['case']==case and r['key']==key]
            d=np.sort(cal[:,j])
            f=GROUPS-np.searchsorted(d,u[:,j],side='left')<RANK
            p=GROUPS-np.searchsorted(d,v[:,j],side='left')<RANK
            roc=GROUPS-np.searchsorted(np.sort(u[:,j]),v[:,j],side='left')<=RANK
            decision[key]=p.mean()
            for k,t in [('false_positive',f.mean()),('power',p.mean()),('empirical_roc',roc.mean()),
                        ('auc',auc[:,j].mean()),('threshold',d[-RANK])]:
                err=max(err,abs(float(r[k])-t))
        train={}
        for row in [r for r in avgs if r['case']==case]:
            tag=row['simulator'];model=row['method']
            e=np.array([decision[f'{model}__{tag}__{j}'] for j in range(REPETITIONS)])
            err=max(err,abs(e.mean()-float(row['mean'])))
            train[model,tag]=e
        for row in [r for r in diffs if r['case']==case]:
            a=train[row['method'],row['simulator']]-train[row['method'],row['other']]
            p=2.*td.sf(abs(a.mean())*np.sqrt(len(a))/a.std(ddof=1),len(a)-1) if a.std()>1.e-14 else float(abs(a.mean())<1.e-14)
            err=max(err,abs(p-float(row['p'])),abs(a.mean()-float(row['delta'])))
        with np.load(ROOT/f'micro_{case}_response.npz',allow_pickle=False) as z:
            for tag in SPECS:
                r,=[r for r in shifts if r['case']==case and r['simulator']==tag]
                q=np.array([np.linalg.norm((z[f'{tag}__{j}']-z['mean'])/z['sd'])/np.sqrt(5) for j in range(REPETITIONS)])
                err=max(err,abs(float(r['rmse'])-q.mean()))
        sources=[921000000+1000000*i+30000*j+100*b
                 for j in range(REPETITIONS) for b in range(4)]
        sources+=[924000000+1000000*i+1000*b for b in range(4)]
        sources+=[927000000+1000000*i+100000*s+1000*b
                  for s in range(3) for b in range(GROUPS*n//BATCH)]
        for seed in sources:
            for j in (0,1,2,8,9):
                assert seed+j not in seeds
                seeds.add(seed+j)
    seq=sorted(diffs,key=lambda r:float(r['p']))
    h=np.minimum(1.,np.maximum.accumulate(np.array([float(r['p']) for r in seq])*np.arange(len(seq),0,-1)))
    err=max(err,abs(h-[float(r['holm']) for r in seq]).max())
    assert len(diffs)==18 and err<1.e-11
    check=dict(rows=len(results),avg=len(avgs),differences=len(diffs),seeds=len(seeds),collisions=0,error=err)
    record('micro_audit',check)
    print(check)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','confirm','summary','null','audit'])
    parser.add_argument('--case',choices=[q[0] for q in sl.CASES_SL])
    args=parser.parse_args()
    if args.action=='verify':verify()
    elif args.action=='summary':summary()
    elif args.action=='null':null_checks()
    elif args.action=='audit':audit()
    else:
        for i,(case,eps,lam,n) in enumerate(sl.CASES_SL):
            if args.case is None or case==args.case:evaluate(i)
        if args.case is None:summary()
