"""Independent checks of the paired fourth-order readout and its assumptions."""
from rotorx_pair import *
from itertools import product
def quadrature():
    rng=np.random.default_rng(2314500010)
    rows=[]
    for p in (1,2,3,4):
        _,z=simulate(6,rng,.2,1,'window',p)
        M=spatial_fields(z)
        unitary=np.linalg.qr(gaussian(rng,(p,p)))[0]
        rotated=spatial_fields(z@unitary)
        swapped=spatial_fields(z[:,::-1])
        eq=max(abs(a[k]-b[k]).max()for alt in (rotated,swapped)for a,b in zip(M,alt)for k in a)
        # Each coordinate has E|w|²=1, E|w|⁴=2, and zero first and
        # second complex moments. This integrates all balanced quartics.
        w=np.r_[0.,np.sqrt(2.)*char(2.*np.pi*np.arange(3)/3.)]
        mass=np.array([.5,1./6.,1./6.,1./6.])
        index=np.array(list(product(range(4),repeat=p)))
        vectors=w[index];weights=.5*np.prod(mass[index],axis=1)
        f=(z@vectors.T).transpose(0,3,1,2).reshape(-1,2,H,1)
        small=scalar_fields(f)
        errors=[abs(a[k]-(b[k].reshape(6,-1)@weights)).max()for a,b in zip(M[:2],small)for k in a]
        # Single-record contrast directly from the two projected stencils.
        for k in (2,4):
            mid=np.arange(k+1,H-k-1)
            U=lambda l:f[:,:,mid-l,0]*f[:,:,mid+l,0]
            direct=(U(1)*U(k).conj()-.5*U(0)*(U(k-1)+U(k+1)).conj()).real.mean((1,2))
            errors.append(abs(M[-1][k]-direct.reshape(6,-1)@weights).max())
        err=max(errors)
        if max(err,eq)>1.e-10:raise ArithmeticError((err,eq))
        rows.append(dict(p=p,directions=len(vectors),rotation=eq,sphere=err))
    write('pair_quadrature',rows)
    print('quadrature',max(r['sphere']for r in rows),flush=True)
def theory(aux,law,sign,u,a,L):
    q=aux['q'];omega=aux['drift'];x=np.exp(-q)
    power=np.sum(abs(aux['gain'])**2,axis=2)
    if law=='window':
        s=(np.arange(8)+.5)/8.
        g=np.exp((q[:,None]/2.+1j*omega[:,0,None])*s)
        D=abs(g.mean(1)*(1./g).mean(1))*np.exp(-.16**2)
    else:D=np.ones(len(x))
    expected=np.mean(power**2,axis=1)*D**2*x**L
    if law=='bounded':expected+=np.mean(power**2,axis=1)*(.8**4/25.)*max(5-L-a,0)
    if law=='mismatch':
        def signal(l):
            return power*char(l*omega)*(np.exp(-.5*l*q)[:,None]+.52**2*(.86*char(.2))**l)
        for v in (signal(a),signal(L)):
            expected-=.5*abs(v[:,0]-v[:,1])**2
    return expected
def monte(n=32768):
    rows=[]
    for j,law in enumerate(KNOWN):
        seed=2314500030+j;rng=np.random.default_rng(seed)
        checks=[]
        for s in parts(n,512):
            u,z,info=simulate(s.stop-s.start,rng,.18,1,law,expose=True)
            B,C,B0,U,J=spatial_fields(z)
            values={}
            for a,L in ((0,1),(0,3),(1,3),(2,4),(3,5)):
                values[f'c{a}{L}']=np.column_stack([C[a,L],theory(info,law,1,u,a,L)])
            for a,L in ((0,1),(1,3),(2,4)):
                p=C[a,L]*np.exp(-2.*info['q'])-C[a,L+2]
                ref=theory(info,law,1,u,a,L)*np.exp(-2.*info['q'])-theory(info,law,1,u,a,L+2)
                values[f'loss{a}{L}']=np.column_stack([p,ref])
                values[f'slope{a}{L}']=np.column_stack([p*u,ref*u])
            checks.append(values)
        for key,z in mixed(checks).items():
            x,y=z.T;v=x-y;se=v.std(ddof=1)/np.sqrt(n)
            rows.append(dict(law=law,seed=seed,n=n,key=key,observed=x.mean(),expected=y.mean(),
                     bias=v.mean(),se=se,z=v.mean()/se))
        print(law,'max |z|',max(abs(r['z'])for r in rows if r['law']==law),flush=True)
    write('pair_population',rows)
    if max(abs(r['z'])for r in rows)>5.:raise ArithmeticError(max(rows,key=lambda r:abs(r['z'])))
if __name__=='__main__':quadrature();monte()
