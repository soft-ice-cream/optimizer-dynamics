"""Three-point quadrature in the retained resonant angle. Only changes continuation values."""
from cost import *
from confirm import design,TESTS,fit_map,gram_slices,fit,score,flat,ci
THETA=np.arange(3)*(2*np.pi/3)
PH=np.exp(1j*THETA)
def integral(a,b,t):
    # Average of exp(-(t-u)a-u b) with u uniform on [0,t].
    x=t*abs(b-a)
    return np.exp(-np.minimum(a,b)*t)*np.divide(-np.expm1(-x),x,out=np.ones_like(x),where=x!=0)
def band(p,z,eps,gaps,method='undamped',wrong=False):
    # Shared-clock paths need only the unrotated evaluation.
    joint=p['shared']
    separate=~joint
    answer={}
    if joint.any():
        a=horizon(rows(p,joint),z[joint],eps,gaps,method)
        for h in gaps:
            answer[h]=np.empty((len(z),3),complex);answer[h][joint]=a[h]
    else:
        for h in gaps:answer[h]=np.empty((len(z),3),complex)
    if not separate.any():return answer
    r=rows(p,separate)
    u=z[separate];n=len(u)
    y=np.repeat(u,3,axis=0)
    y[:,1]*=np.tile(PH,n)
    rp=rows(r,np.repeat(np.arange(n),3))
    if method=='undamped':traj=orbit(rp,y,eps,grid=gaps,attenuate=False)
    else:traj=trajectory(rp,y,steps=int(method),eps=eps,grid=gaps)
    lam=r['clock'][:,None]**2
    center=lam*np.array([2.,2.,4.])
    pos=lam*np.array([2.,10.,16.])
    neg=lam*np.array([10.,2.,0.])
    offset=np.stack([np.ones(3),PH.conj(),PH.conj()],-1)
    for k,h in enumerate(gaps):
        t=h*eps
        v=-np.expm1(-2*r['gamma']*t)*r['force']*.5+r['sigma']**2
        f=F(traj[:,k].reshape(n,3,2),np.sqrt(v)[:,None])*offset
        sp=(f*PH.conj()[None,:,None]).mean(1)
        sn=(f*PH[None,:,None]).mean(1)
        if wrong:sp,sn=sn,sp
        e=np.exp(-center*t)
        answer[h][separate]=e*f[:,0]+(integral(center,pos,t)-e)*sp+(integral(center,neg,t)-e)*sn
    return answer
def increment(p,seed,method,wrong=False,eps=.06,grid=GRID):
    fn=lambda p,z,eps,gaps,key:band(p,z,eps,gaps,key,wrong)
    return fast(p,seed,True,eps,grid,method,fn)
def test():
    p=gen.setup(96,23415)
    s=init(p)
    m=~p['nonlinear']
    a=band(p,s,.06,GRID)
    for h in GRID:
        assert np.max(abs(a[h][m]-moment(p,s,h,.06)[m]))<1.e-12
    # Check exact Fourier directions in a clock-only first-order example.
    rate=np.array([1.,2.,3.])
    assert np.allclose(integral(rate,rate,.4),np.exp(-rate*.4))
    check=[]
    for kap in [.02,.01,.005,.0025]:
        p['shared'][:]=False;p['delta'][:]=0.;p['gamma'][:]=0.;p['kappa'][:]=kap
        # Test the derivative about zero coupling, no additive diffusion, arbitrary measurement.
        t=.48
        u0=moment(p,s,8,.06)
        val=band(p,s,.06,(8,))[8]
        w=N(s,p)
        def diff(v):return jets(s,p,v,0*v,0*v)[1]
        b=diff(w);d=diff(w*np.array([1j,-1j]))
        lam=p['clock'][:,None]**2
        rate=lam*np.array([2.,2.,4.])
        pred=.5*t*((b-1j*d)*integral(rate,lam*np.array([2.,10.,16.]),t)
                   +(b+1j*d)*integral(rate,lam*np.array([10.,2.,0.]),t))
        check.append(np.sqrt(np.mean(abs(val-u0-pred)**2)))
    assert np.allclose(np.array(check[1:])/check[:-1],.25,rtol=.05)
    (OUT/'harmonic_check.json').write_text(json.dumps(dict(errors=check),indent=2))
def run():
    test()
    cases=('average','8','band','band8','wrong')
    out=[];n=256;r=24
    for stress in (0,1):
        testset=design(8192,TESTS[stress],bool(stress),True)
        for block in range(8):
            seed=8570100+stress*4000+block*100
            p0,d,g,x,rot,tape=design(n,seed,stress)
            ix=np.repeat(np.arange(n),r)
            p=rows(p0,ix)
            L=fit_map(x)
            G=gram_slices(d,g,tape)
            t=time.perf_counter()
            y=F(true_path(p,seed+3,.06),p['sigma'][:,None])
            forward=time.perf_counter()-t
            compar={}
            for key in cases[::1-2*(block%2)]:
                t=time.perf_counter()
                solver='8' if key.endswith('8') else 'undamped'
                if key in ('average','8'):a=fast(p,seed+3,method=solver)
                else:a=increment(p,seed+3,solver,key=='wrong')
                dt=time.perf_counter()-t
                compar[key]=a
                M=(y+a).reshape(n,r,4,3)*rot[:,None]
                z=flat(M)
                z-=z.mean(1,keepdims=True)
                gv=((z@G)*z).sum((1,2))/(r-1)
                w=fit(M,d,g,L)
                risk,v,_=score(w,testset)
                out.append(dict(stress=stress,block=block,seed=seed,method=key,
                   forward=forward,seconds=dt,noise=v,grad=gv.mean(),risk=risk.mean(),
                   shared=gv[p0['shared']].mean(),separate=gv[~p0['shared']].mean(),
                   active=gv[~p0['shared'] & p0['nonlinear']].mean()))
            for key,base in [('band','average'),('band8','8'),('wrong','average')]:
                assert np.max(abs((compar[key]-compar[base])[p['shared']]))<1.e-11
            print(stress,block,flush=True)
            save('harmonic',out)
if __name__=='__main__':run()
